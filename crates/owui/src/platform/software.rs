//! Pure-Rust CPU software rasterizer and 8×8 verification bitmap font for Stage 1 presentation.
//!
//! Produces `0x00RRGGBB` pixel buffers consumed by `softbuffer` without `unsafe` code or platform
//! handle dependencies so rasterization semantics remain deterministically testable headlessly.

use std::error::Error;
use std::fmt;

use crate::color::Color;
use crate::layout::{Point, Rect};
use crate::scene::{Primitive, Scene};

use super::SurfaceMetrics;

/// Operational failure during software buffer sizing or rasterization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RasterError {
    DimensionOverflow { width: u32, height: u32 },
    BufferTooSmall { expected: usize, actual: usize },
}

impl fmt::Display for RasterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionOverflow { width, height } => {
                write!(f, "surface pixel count overflowed usize ({width}x{height})")
            }
            Self::BufferTooSmall { expected, actual } => {
                write!(
                    f,
                    "presentation buffer length {actual} is smaller than required {expected} pixels"
                )
            }
        }
    }
}

impl Error for RasterError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PixelRect {
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
}

impl PixelRect {
    fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    fn intersect(self, other: Self) -> Self {
        let x0 = self.x0.max(other.x0);
        let y0 = self.y0.max(other.y0);
        let x1 = self.x1.min(other.x1).max(x0);
        let y1 = self.y1.min(other.y1).max(y0);
        Self { x0, y0, x1, y1 }
    }
}

#[derive(Clone, Copy)]
struct QuantizedColor {
    r: u32,
    g: u32,
    b: u32,
    a: u32,
    packed_rgb: u32,
}

impl QuantizedColor {
    fn from_color(color: Color) -> Self {
        let r = (color.r.clamp(0.0, 1.0) * 255.0).round() as u32;
        let g = (color.g.clamp(0.0, 1.0) * 255.0).round() as u32;
        let b = (color.b.clamp(0.0, 1.0) * 255.0).round() as u32;
        let a = (color.a.clamp(0.0, 1.0) * 255.0).round() as u32;
        Self {
            r,
            g,
            b,
            a,
            packed_rgb: (r << 16) | (g << 8) | b,
        }
    }

    #[inline]
    fn blend_over(self, dst: u32) -> u32 {
        if self.a >= 255 {
            return self.packed_rgb;
        }
        if self.a == 0 {
            return dst;
        }
        let inv_a = 255 - self.a;
        let dst_r = (dst >> 16) & 0xFF;
        let dst_g = (dst >> 8) & 0xFF;
        let dst_b = dst & 0xFF;

        let out_r = (self.r * self.a + dst_r * inv_a + 127) / 255;
        let out_g = (self.g * self.a + dst_g * inv_a + 127) / 255;
        let out_b = (self.b * self.a + dst_b * inv_a + 127) / 255;
        (out_r << 16) | (out_g << 8) | out_b
    }
}

fn quantize_logical_bounds(
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    scale: f64,
    viewport: PixelRect,
) -> PixelRect {
    if max_x <= min_x || max_y <= min_y {
        return PixelRect {
            x0: 0,
            y0: 0,
            x1: 0,
            y1: 0,
        };
    }

    let max_w = viewport.x1 as f64;
    let max_h = viewport.y1 as f64;
    let px0 = (min_x * scale).round().clamp(0.0, max_w) as usize;
    let py0 = (min_y * scale).round().clamp(0.0, max_h) as usize;
    let px1 = (max_x * scale).round().clamp(0.0, max_w) as usize;
    let py1 = (max_y * scale).round().clamp(0.0, max_h) as usize;

    PixelRect {
        x0: px0,
        y0: py0,
        x1: px1.max(px0),
        y1: py1.max(py0),
    }
    .intersect(viewport)
}

fn rect_to_pixel_bounds(rect: Rect, offset: Point, scale: f64, clip: PixelRect) -> PixelRect {
    let min_x = f64::from(offset.x) + f64::from(rect.origin.x);
    let min_y = f64::from(offset.y) + f64::from(rect.origin.y);
    let max_x = min_x + f64::from(rect.size.width);
    let max_y = min_y + f64::from(rect.size.height);
    quantize_logical_bounds(min_x, min_y, max_x, max_y, scale, clip)
}

fn fill_pixel_rect(pixels: &mut [u32], stride: usize, bounds: PixelRect, color: QuantizedColor) {
    if bounds.is_empty() || color.a == 0 {
        return;
    }

    if color.a >= 255 {
        for y in bounds.y0..bounds.y1 {
            let row_start = y * stride;
            pixels[row_start + bounds.x0..row_start + bounds.x1].fill(color.packed_rgb);
        }
    } else {
        for y in bounds.y0..bounds.y1 {
            let row = &mut pixels[y * stride + bounds.x0..y * stride + bounds.x1];
            for dst in row {
                *dst = color.blend_over(*dst);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "stroke rasterizer takes destination buffer, stride, geometry, scale, and clip"
)]
fn rasterize_stroke_rect(
    pixels: &mut [u32],
    stride: usize,
    rect: Rect,
    offset: Point,
    width: f32,
    color: QuantizedColor,
    scale: f64,
    clip: PixelRect,
    viewport: PixelRect,
) {
    if color.a == 0 || width <= 0.0 {
        return;
    }

    let min_x = f64::from(offset.x) + f64::from(rect.origin.x);
    let min_y = f64::from(offset.y) + f64::from(rect.origin.y);
    let max_x = min_x + f64::from(rect.size.width);
    let max_y = min_y + f64::from(rect.size.height);
    let outer = quantize_logical_bounds(min_x, min_y, max_x, max_y, scale, viewport);
    if outer.is_empty() {
        return;
    }

    let stroke = f64::from(width);
    let inner_min_x = min_x + stroke;
    let inner_min_y = min_y + stroke;
    let inner_max_x = max_x - stroke;
    let inner_max_y = max_y - stroke;

    if inner_max_x <= inner_min_x || inner_max_y <= inner_min_y {
        fill_pixel_rect(pixels, stride, outer.intersect(clip), color);
        return;
    }

    let mut inner = quantize_logical_bounds(
        inner_min_x,
        inner_min_y,
        inner_max_x,
        inner_max_y,
        scale,
        outer,
    );
    // Ensure a positive logical stroke always remains at least 1 physical pixel thick when outer allows it.
    if inner.x0 == outer.x0 && outer.x1 > outer.x0 {
        inner.x0 = (outer.x0 + 1).min(outer.x1);
    }
    if inner.y0 == outer.y0 && outer.y1 > outer.y0 {
        inner.y0 = (outer.y0 + 1).min(outer.y1);
    }
    if inner.x1 == outer.x1 && outer.x1 > inner.x0 {
        inner.x1 = outer.x1 - 1;
    }
    if inner.y1 == outer.y1 && outer.y1 > inner.y0 {
        inner.y1 = outer.y1 - 1;
    }

    if inner.is_empty() {
        fill_pixel_rect(pixels, stride, outer.intersect(clip), color);
        return;
    }

    // Four disjoint bands avoid double-blending translucent stroke corners.
    let top = PixelRect {
        x0: outer.x0,
        y0: outer.y0,
        x1: outer.x1,
        y1: inner.y0,
    };
    let bottom = PixelRect {
        x0: outer.x0,
        y0: inner.y1,
        x1: outer.x1,
        y1: outer.y1,
    };
    let left = PixelRect {
        x0: outer.x0,
        y0: inner.y0,
        x1: inner.x0,
        y1: inner.y1,
    };
    let right = PixelRect {
        x0: inner.x1,
        y0: inner.y0,
        x1: outer.x1,
        y1: inner.y1,
    };

    fill_pixel_rect(pixels, stride, top.intersect(clip), color);
    fill_pixel_rect(pixels, stride, bottom.intersect(clip), color);
    fill_pixel_rect(pixels, stride, left.intersect(clip), color);
    fill_pixel_rect(pixels, stride, right.intersect(clip), color);
}

#[expect(
    clippy::too_many_arguments,
    reason = "text rasterizer takes destination buffer, stride, origin, text, color, scale, and clip"
)]
fn rasterize_text(
    pixels: &mut [u32],
    stride: usize,
    origin: Point,
    offset: Point,
    text: &str,
    color: QuantizedColor,
    scale: f64,
    clip: PixelRect,
) {
    if color.a == 0 || text.is_empty() || clip.is_empty() {
        return;
    }

    // Each 8×8 glyph texel spans 2.0 logical units (16×16 logical cell, integer-snapped in physical
    // pixels so strokes stay uniform across 100% / 125% / 150% / 200% DPI scales).
    let texel_px = (1.75 * scale).round().max(1.0) as isize;
    let glyph_advance_px = 8 * texel_px;
    let line_advance_px = 10 * texel_px;

    let base_x = ((f64::from(offset.x) + f64::from(origin.x)) * scale).round() as isize;
    let mut cursor_x = base_x;
    let mut cursor_y = ((f64::from(offset.y) + f64::from(origin.y)) * scale).round() as isize;

    for ch in text.chars() {
        match ch {
            '\n' => {
                cursor_x = base_x;
                cursor_y = cursor_y.saturating_add(line_advance_px);
                continue;
            }
            '\r' => continue,
            '\t' => {
                cursor_x = cursor_x.saturating_add(glyph_advance_px * 4);
                continue;
            }
            _ => {}
        }

        if let Some(rows) = ascii_glyph_8x8(ch) {
            draw_8x8_bitmap(
                pixels, stride, cursor_x, cursor_y, texel_px, &rows, color, clip,
            );
            cursor_x = cursor_x.saturating_add(glyph_advance_px);
        } else {
            // Non-ASCII fallback verification glyph (double-width bordered emblem so CJK / Unicode
            // commits remain visibly verifiable before Stage 3 text shaping lands).
            draw_wide_fallback_glyph(pixels, stride, cursor_x, cursor_y, texel_px, color, clip);
            cursor_x = cursor_x.saturating_add(glyph_advance_px * 2);
        }
    }
}

#[inline]
fn write_scanline_span(
    pixels: &mut [u32],
    stride: usize,
    y0: usize,
    y1: usize,
    x0: usize,
    x1: usize,
    color: QuantizedColor,
) {
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    if color.a >= 255 {
        for y in y0..y1 {
            let row = y * stride;
            pixels[row + x0..row + x1].fill(color.packed_rgb);
        }
    } else {
        for y in y0..y1 {
            for dst in &mut pixels[y * stride + x0..y * stride + x1] {
                *dst = color.blend_over(*dst);
            }
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "glyph blitter takes destination buffer, stride, cell coordinates, bitmap, color, and clip"
)]
fn draw_8x8_bitmap(
    pixels: &mut [u32],
    stride: usize,
    cell_x: isize,
    cell_y: isize,
    texel_px: isize,
    rows: &[u8; 8],
    color: QuantizedColor,
    clip: PixelRect,
) {
    let cell_end_x = cell_x.saturating_add(8 * texel_px);
    let cell_end_y = cell_y.saturating_add(8 * texel_px);
    if cell_end_x <= clip.x0 as isize
        || cell_end_y <= clip.y0 as isize
        || cell_x >= clip.x1 as isize
        || cell_y >= clip.y1 as isize
    {
        return;
    }

    for (row_idx, &bits) in rows.iter().enumerate() {
        if bits == 0 {
            continue;
        }
        let py0 = cell_y + (row_idx as isize) * texel_px;
        let py1 = py0 + texel_px;
        if py1 <= clip.y0 as isize || py0 >= clip.y1 as isize {
            continue;
        }
        let y0 = (py0.max(clip.y0 as isize)) as usize;
        let y1 = (py1.min(clip.y1 as isize)) as usize;

        let mut col = 0_isize;
        while col < 8 {
            if (bits & (0x80 >> col)) == 0 {
                col += 1;
                continue;
            }
            let run_start = col;
            col += 1;
            while col < 8 && (bits & (0x80 >> col)) != 0 {
                col += 1;
            }
            let px0 = cell_x + run_start * texel_px;
            let px1 = cell_x + col * texel_px;
            if px1 <= clip.x0 as isize || px0 >= clip.x1 as isize {
                continue;
            }
            let x0 = (px0.max(clip.x0 as isize)) as usize;
            let x1 = (px1.min(clip.x1 as isize)) as usize;
            write_scanline_span(pixels, stride, y0, y1, x0, x1, color);
        }
    }
}

fn draw_wide_fallback_glyph(
    pixels: &mut [u32],
    stride: usize,
    cell_x: isize,
    cell_y: isize,
    texel_px: isize,
    color: QuantizedColor,
    clip: PixelRect,
) {
    // 14×7 texel bordered box with an interior cross bar inside a 16×8 double-width cell.
    const WIDE_ROWS: [u16; 7] = [
        0b1111_1111_1111_1100,
        0b1000_0011_0000_0100,
        0b1000_0011_0000_0100,
        0b1111_1111_1111_1100,
        0b1000_0011_0000_0100,
        0b1000_0011_0000_0100,
        0b1111_1111_1111_1100,
    ];

    for (row_idx, &bits) in WIDE_ROWS.iter().enumerate() {
        let py0 = cell_y + (row_idx as isize) * texel_px;
        let py1 = py0 + texel_px;
        if py1 <= clip.y0 as isize || py0 >= clip.y1 as isize {
            continue;
        }
        let y0 = (py0.max(clip.y0 as isize)) as usize;
        let y1 = (py1.min(clip.y1 as isize)) as usize;

        let mut col = 0_isize;
        while col < 14 {
            if (bits & (0x8000 >> col)) == 0 {
                col += 1;
                continue;
            }
            let run_start = col;
            col += 1;
            while col < 14 && (bits & (0x8000 >> col)) != 0 {
                col += 1;
            }
            let px0 = cell_x + run_start * texel_px;
            let px1 = cell_x + col * texel_px;
            if px1 <= clip.x0 as isize || px0 >= clip.x1 as isize {
                continue;
            }
            let x0 = (px0.max(clip.x0 as isize)) as usize;
            let x1 = (px1.min(clip.x1 as isize)) as usize;
            write_scanline_span(pixels, stride, y0, y1, x0, x1, color);
        }
    }
}

/// Rasterizes a composed [`Scene`] into a `0x00RRGGBB` pixel slice matching `metrics`.
#[cfg_attr(
    not(any(test, windows, target_os = "macos", target_os = "linux")),
    expect(dead_code, reason = "invoked by desktop software presenter")
)]
pub(crate) fn rasterize_scene(
    pixels: &mut [u32],
    metrics: SurfaceMetrics,
    scene: &Scene,
) -> Result<(), RasterError> {
    let width = metrics.physical_width() as usize;
    let height = metrics.physical_height() as usize;
    let required = width
        .checked_mul(height)
        .ok_or(RasterError::DimensionOverflow {
            width: metrics.physical_width(),
            height: metrics.physical_height(),
        })?;

    if pixels.len() < required {
        return Err(RasterError::BufferTooSmall {
            expected: required,
            actual: pixels.len(),
        });
    }
    if required == 0 {
        return Ok(());
    }

    let frame = &mut pixels[..required];
    frame.fill(0x0000_0000);

    let scale = metrics.scale_factor();
    let viewport = PixelRect {
        x0: 0,
        y0: 0,
        x1: width,
        y1: height,
    };

    for group in scene.groups() {
        let clip = match group.clip {
            Some(logical_clip) => rect_to_pixel_bounds(logical_clip, Point::ZERO, scale, viewport),
            None => viewport,
        };
        if clip.is_empty() {
            continue;
        }

        for primitive in group.primitives.iter() {
            match primitive {
                Primitive::FillRect { rect, color } => {
                    let qcolor = QuantizedColor::from_color(*color);
                    let bounds = rect_to_pixel_bounds(*rect, group.window_origin, scale, clip);
                    fill_pixel_rect(frame, width, bounds, qcolor);
                }
                Primitive::StrokeRect {
                    rect,
                    color,
                    width: stroke_width,
                } => {
                    let qcolor = QuantizedColor::from_color(*color);
                    rasterize_stroke_rect(
                        frame,
                        width,
                        *rect,
                        group.window_origin,
                        *stroke_width,
                        qcolor,
                        scale,
                        clip,
                        viewport,
                    );
                }
                Primitive::Text {
                    origin,
                    text,
                    color,
                } => {
                    let qcolor = QuantizedColor::from_color(*color);
                    rasterize_text(
                        frame,
                        width,
                        *origin,
                        group.window_origin,
                        text,
                        qcolor,
                        scale,
                        clip,
                    );
                }
            }
        }
    }

    Ok(())
}

/// MSB-left 8×8 printable ASCII bitmap font (`0x20..=0x7E`).
fn ascii_glyph_8x8(ch: char) -> Option<[u8; 8]> {
    if !(' '..='~').contains(&ch) {
        return None;
    }
    Some(ASCII_8X8[(ch as usize) - (' ' as usize)])
}

const ASCII_8X8: [[u8; 8]; 95] = [
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // ' '
    [0x18, 0x3C, 0x3C, 0x18, 0x18, 0x00, 0x18, 0x00], // '!'
    [0x6C, 0x6C, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00], // '"'
    [0x6C, 0x6C, 0xFE, 0x6C, 0xFE, 0x6C, 0x6C, 0x00], // '#'
    [0x18, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x18, 0x00], // '$'
    [0x00, 0xC6, 0xCC, 0x18, 0x30, 0x66, 0xC6, 0x00], // '%'
    [0x38, 0x6C, 0x38, 0x76, 0xDC, 0xCC, 0x76, 0x00], // '&'
    [0x18, 0x18, 0x30, 0x00, 0x00, 0x00, 0x00, 0x00], // '\''
    [0x0C, 0x18, 0x30, 0x30, 0x30, 0x18, 0x0C, 0x00], // '('
    [0x30, 0x18, 0x0C, 0x0C, 0x0C, 0x18, 0x30, 0x00], // ')'
    [0x00, 0x66, 0x3C, 0xFF, 0x3C, 0x66, 0x00, 0x00], // '*'
    [0x00, 0x18, 0x18, 0x7E, 0x18, 0x18, 0x00, 0x00], // '+'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x30], // ','
    [0x00, 0x00, 0x00, 0x7E, 0x00, 0x00, 0x00, 0x00], // '-'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x18, 0x00], // '.'
    [0x06, 0x0C, 0x18, 0x30, 0x60, 0xC0, 0x80, 0x00], // '/'
    [0x7C, 0xC6, 0xCE, 0xD6, 0xE6, 0xC6, 0x7C, 0x00], // '0'
    [0x18, 0x38, 0x18, 0x18, 0x18, 0x18, 0x7E, 0x00], // '1'
    [0x7C, 0xC6, 0x06, 0x1C, 0x30, 0x66, 0xFE, 0x00], // '2'
    [0x7C, 0xC6, 0x06, 0x3C, 0x06, 0xC6, 0x7C, 0x00], // '3'
    [0x1C, 0x3C, 0x6C, 0xCC, 0xFE, 0x0C, 0x1E, 0x00], // '4'
    [0xFE, 0xC0, 0xFC, 0x06, 0x06, 0xC6, 0x7C, 0x00], // '5'
    [0x38, 0x60, 0xC0, 0xFC, 0xC6, 0xC6, 0x7C, 0x00], // '6'
    [0xFE, 0xC6, 0x0C, 0x18, 0x30, 0x30, 0x30, 0x00], // '7'
    [0x7C, 0xC6, 0xC6, 0x7C, 0xC6, 0xC6, 0x7C, 0x00], // '8'
    [0x7C, 0xC6, 0xC6, 0x7E, 0x06, 0x0C, 0x78, 0x00], // '9'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x00], // ':'
    [0x00, 0x18, 0x18, 0x00, 0x00, 0x18, 0x18, 0x30], // ';'
    [0x0C, 0x18, 0x30, 0x60, 0x30, 0x18, 0x0C, 0x00], // '<'
    [0x00, 0x00, 0x7E, 0x00, 0x00, 0x7E, 0x00, 0x00], // '='
    [0x60, 0x30, 0x18, 0x0C, 0x18, 0x30, 0x60, 0x00], // '>'
    [0x7C, 0xC6, 0x0C, 0x18, 0x18, 0x00, 0x18, 0x00], // '?'
    [0x7C, 0xC6, 0xDE, 0xDE, 0xDE, 0xC0, 0x78, 0x00], // '@'
    [0x38, 0x6C, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00], // 'A'
    [0xFC, 0x66, 0x66, 0x7C, 0x66, 0x66, 0xFC, 0x00], // 'B'
    [0x3C, 0x66, 0xC0, 0xC0, 0xC0, 0x66, 0x3C, 0x00], // 'C'
    [0xF8, 0x6C, 0x66, 0x66, 0x66, 0x6C, 0xF8, 0x00], // 'D'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x62, 0xFE, 0x00], // 'E'
    [0xFE, 0x62, 0x68, 0x78, 0x68, 0x60, 0xF0, 0x00], // 'F'
    [0x3C, 0x66, 0xC0, 0xC0, 0xCE, 0x66, 0x3E, 0x00], // 'G'
    [0xC6, 0xC6, 0xC6, 0xFE, 0xC6, 0xC6, 0xC6, 0x00], // 'H'
    [0x3C, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'I'
    [0x1E, 0x0C, 0x0C, 0x0C, 0xCC, 0xCC, 0x78, 0x00], // 'J'
    [0xE6, 0x66, 0x6C, 0x78, 0x6C, 0x66, 0xE6, 0x00], // 'K'
    [0xF0, 0x60, 0x60, 0x60, 0x62, 0x66, 0xFE, 0x00], // 'L'
    [0xC6, 0xEE, 0xFE, 0xFE, 0xD6, 0xC6, 0xC6, 0x00], // 'M'
    [0xC6, 0xE6, 0xF6, 0xDE, 0xCE, 0xC6, 0xC6, 0x00], // 'N'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'O'
    [0xFC, 0x66, 0x66, 0x7C, 0x60, 0x60, 0xF0, 0x00], // 'P'
    [0x7C, 0xC6, 0xC6, 0xC6, 0xD6, 0xDE, 0x7C, 0x06], // 'Q'
    [0xFC, 0x66, 0x66, 0x7C, 0x6C, 0x66, 0xE6, 0x00], // 'R'
    [0x7C, 0xC6, 0x60, 0x38, 0x0C, 0xC6, 0x7C, 0x00], // 'S'
    [0x7E, 0x5A, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'T'
    [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'U'
    [0xC6, 0xC6, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x00], // 'V'
    [0xC6, 0xC6, 0xD6, 0xFE, 0xFE, 0xEE, 0xC6, 0x00], // 'W'
    [0xC6, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0xC6, 0x00], // 'X'
    [0x66, 0x66, 0x66, 0x3C, 0x18, 0x18, 0x3C, 0x00], // 'Y'
    [0xFE, 0xC6, 0x8C, 0x18, 0x32, 0x66, 0xFE, 0x00], // 'Z'
    [0x3C, 0x30, 0x30, 0x30, 0x30, 0x30, 0x3C, 0x00], // '['
    [0xC0, 0x60, 0x30, 0x18, 0x0C, 0x06, 0x02, 0x00], // '\\'
    [0x3C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x3C, 0x00], // ']'
    [0x10, 0x38, 0x6C, 0xC6, 0x00, 0x00, 0x00, 0x00], // '^'
    [0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF], // '_'
    [0x30, 0x18, 0x0C, 0x00, 0x00, 0x00, 0x00, 0x00], // '`'
    [0x00, 0x00, 0x78, 0x0C, 0x7C, 0xCC, 0x76, 0x00], // 'a'
    [0xE0, 0x60, 0x7C, 0x66, 0x66, 0x66, 0xDC, 0x00], // 'b'
    [0x00, 0x00, 0x7C, 0xC6, 0xC0, 0xC6, 0x7C, 0x00], // 'c'
    [0x1C, 0x0C, 0x7C, 0xCC, 0xCC, 0xCC, 0x76, 0x00], // 'd'
    [0x00, 0x00, 0x7C, 0xC6, 0xFE, 0xC0, 0x7C, 0x00], // 'e'
    [0x38, 0x6C, 0x60, 0xF8, 0x60, 0x60, 0xF0, 0x00], // 'f'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x78], // 'g'
    [0xE0, 0x60, 0x6C, 0x76, 0x66, 0x66, 0xE6, 0x00], // 'h'
    [0x18, 0x00, 0x38, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'i'
    [0x06, 0x00, 0x06, 0x06, 0x06, 0x66, 0x66, 0x3C], // 'j'
    [0xE0, 0x60, 0x66, 0x6C, 0x78, 0x6C, 0xE6, 0x00], // 'k'
    [0x38, 0x18, 0x18, 0x18, 0x18, 0x18, 0x3C, 0x00], // 'l'
    [0x00, 0x00, 0xEC, 0xFE, 0xD6, 0xD6, 0xC6, 0x00], // 'm'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x66, 0x66, 0x00], // 'n'
    [0x00, 0x00, 0x7C, 0xC6, 0xC6, 0xC6, 0x7C, 0x00], // 'o'
    [0x00, 0x00, 0xDC, 0x66, 0x66, 0x7C, 0x60, 0xF0], // 'p'
    [0x00, 0x00, 0x76, 0xCC, 0xCC, 0x7C, 0x0C, 0x1E], // 'q'
    [0x00, 0x00, 0xDC, 0x76, 0x60, 0x60, 0xF0, 0x00], // 'r'
    [0x00, 0x00, 0x7E, 0xC0, 0x7C, 0x06, 0xFC, 0x00], // 's'
    [0x30, 0x30, 0xFC, 0x30, 0x30, 0x36, 0x1C, 0x00], // 't'
    [0x00, 0x00, 0xCC, 0xCC, 0xCC, 0xCC, 0x76, 0x00], // 'u'
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x6C, 0x38, 0x00], // 'v'
    [0x00, 0x00, 0xC6, 0xD6, 0xD6, 0xFE, 0x6C, 0x00], // 'w'
    [0x00, 0x00, 0xC6, 0x6C, 0x38, 0x6C, 0xC6, 0x00], // 'x'
    [0x00, 0x00, 0xC6, 0xC6, 0xC6, 0x7E, 0x06, 0x7C], // 'y'
    [0x00, 0x00, 0xFE, 0x8C, 0x18, 0x32, 0xFE, 0x00], // 'z'
    [0x0E, 0x18, 0x18, 0x70, 0x18, 0x18, 0x0E, 0x00], // '{'
    [0x18, 0x18, 0x18, 0x00, 0x18, 0x18, 0x18, 0x00], // '|'
    [0x70, 0x18, 0x18, 0x0E, 0x18, 0x18, 0x70, 0x00], // '}'
    [0x76, 0xDC, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00], // '~'
];

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::element::ElementId;
    use crate::identity::{NodeSlotKey, TreeDomain};
    use crate::layout::Size;
    use crate::scene::DrawGroup;

    #[test]
    fn rasterize_scene_clips_blends_and_avoids_double_stroke_corners() {
        let metrics = SurfaceMetrics::try_new(40, 40, 1.0).unwrap();
        let scene = Scene::from_groups(vec![DrawGroup {
            element: ElementId {
                tree: TreeDomain::allocate(),
                slot: NodeSlotKey::default(),
            },
            window_origin: Point::ZERO,
            clip: Some(Rect::new(Point::ZERO, Size::new(30.0, 30.0))),
            primitives: Arc::from([
                Primitive::FillRect {
                    rect: Rect::new(Point::ZERO, Size::new(30.0, 30.0)),
                    color: Color::rgb8(0xFF, 0x00, 0x00),
                },
                Primitive::FillRect {
                    rect: Rect::new(Point::new(4.0, 4.0), Size::new(8.0, 8.0)),
                    color: Color::rgba(0.0, 1.0, 0.0, 0.5),
                },
                Primitive::StrokeRect {
                    rect: Rect::new(Point::ZERO, Size::new(20.0, 20.0)),
                    color: Color::rgba(0.0, 0.0, 1.0, 0.5),
                    width: 2.0,
                },
                Primitive::Text {
                    origin: Point::new(2.0, 12.0),
                    text: Arc::from("A你"),
                    color: Color::WHITE,
                },
            ]),
        }]);

        let mut buf = vec![0_u32; 40 * 40];
        rasterize_scene(&mut buf, metrics, &scene).unwrap();

        assert_eq!(buf[3 * 40 + 25], 0x00FF_0000);
        assert_eq!(buf[18 * 40 + 32], 0x0000_0000); // wide glyph clipped at x = 30
        assert_eq!(buf[6 * 40 + 6], 0x007F_8000); // 50% green blended over red
        assert_eq!(buf[0], buf[10]); // stroke corner blended once, matching top edge
        assert!((12..28).any(|y| (2..30).any(|x| buf[y * 40 + x] == 0x00FF_FFFF)));

        let mut tiny = [0_u32; 4];
        assert!(matches!(
            rasterize_scene(&mut tiny, metrics, &scene),
            Err(RasterError::BufferTooSmall {
                expected: 1600,
                actual: 4
            })
        ));
    }
}
