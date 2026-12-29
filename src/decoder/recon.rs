//! Prediction and reconstruction calls of the residual syntax: intra
//! prediction edges (8.5.1), inter prediction (8.5.2), dequantisation and
//! the inverse transform (8.6.2).

// Loops index arrays the way the specification's formulas do.
#![allow(clippy::needless_range_loop)]

use super::block::FrameDec;
use super::inter_scale;
use crate::consts::{
    BLOCK_8X8, INTERP_EXTEND, INTRA_FRAME, LAST_FRAME, SEG_LVL_ALT_Q, TX_4X4, TX_32X32,
};
use crate::dsp::{inter, intra, itx, pixel};
use crate::tables::{AC_QLOOKUP, DC_QLOOKUP, NUM_8X8_HIGH, NUM_8X8_WIDE};
use crate::{Error, Result};

impl FrameDec<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn predict_intra(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        have_left: bool,
        have_above: bool,
        not_on_right: bool,
        tx_sz: u8,
        block_idx: usize,
    ) {
        let mode = if plane > 0 {
            self.b.uv_mode
        } else if self.b.mi_size >= BLOCK_8X8 {
            self.b.y_mode
        } else {
            self.b.sub_modes[block_idx]
        };
        let log2 = u32::from(tx_sz) + 2;
        let size = 1usize << log2;
        let (sx, sy) = if plane > 0 {
            (self.ss_x, self.ss_y)
        } else {
            (0, 0)
        };
        let max_x = ((self.mi_cols as usize * 8) >> sx) - 1;
        let max_y = ((self.mi_rows as usize * 8) >> sy) - 1;
        let base = 1i32 << (self.bit_depth - 1);
        let buf = &mut self.planes[plane];
        let stride = buf.stride;
        let mut above = [0i32; 65];
        let mut left = [0i32; 32];
        if have_above {
            // Row y - 1, indexed by plane column: of the buffer, or above a
            // band of rows the row handed down by the band above.
            let row: &[u16] = if y == buf.y0 && y > 0 {
                &self.above_line[plane][buf.x0..]
            } else {
                &buf.data[buf.at(buf.x0, y - 1)..]
            };
            let row = |xx: usize| row[xx - buf.x0];
            for i in 0..size {
                above[1 + i] = i32::from(row(max_x.min(x + i)));
            }
            if not_on_right && tx_sz == TX_4X4 {
                for i in size..2 * size {
                    above[1 + i] = i32::from(row(max_x.min(x + i)));
                }
            } else {
                for i in size..2 * size {
                    above[1 + i] = above[size];
                }
            }
            above[0] = if have_left {
                i32::from(row(max_x.min(x - 1)))
            } else {
                base + 1
            };
        } else {
            for v in above.iter_mut().skip(1).take(2 * size) {
                *v = base - 1;
            }
            above[0] = base - 1;
        }
        if have_left {
            for (i, l) in left.iter_mut().enumerate().take(size) {
                *l = i32::from(buf.data[buf.at(x - 1, max_y.min(y + i))]);
            }
        } else {
            for l in left.iter_mut().take(size) {
                *l = base + 1;
            }
        }
        let off = buf.at(x, y);
        let buf = &mut self.planes[plane];
        intra::predict(
            mode,
            log2,
            &above,
            &left,
            have_left,
            have_above,
            self.bit_depth,
            &mut buf.data[off..],
            stride,
        );
    }

    /// The inter prediction process (8.5.2) for one plane region.
    pub(crate) fn predict_inter(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        block_idx: usize,
    ) -> Result<()> {
        let is_compound = self.b.ref_frame[1] > INTRA_FRAME;
        for ref_list in 0..=usize::from(is_compound) {
            // Motion vector selection (8.5.2.1).
            let bm = &self.b.block_mvs[ref_list];
            let mv = if plane == 0 || self.b.mi_size >= BLOCK_8X8 {
                bm[block_idx]
            } else {
                match self.uv_tx_subsampling() {
                    (0, 0) => bm[block_idx],
                    (0, _) => [
                        q2(bm[block_idx][0] + bm[block_idx + 2][0]),
                        q2(bm[block_idx][1] + bm[block_idx + 2][1]),
                    ],
                    (_, 0) => [
                        q2(bm[block_idx][0] + bm[block_idx + 1][0]),
                        q2(bm[block_idx][1] + bm[block_idx + 1][1]),
                    ],
                    _ => [
                        q4(bm[0][0] + bm[1][0] + bm[2][0] + bm[3][0]),
                        q4(bm[0][1] + bm[1][1] + bm[2][1] + bm[3][1]),
                    ],
                }
            };
            // Motion vector clamping (8.5.2.2).
            let (sx, sy) = if plane > 0 {
                (self.ss_x as i32, self.ss_y as i32)
            } else {
                (0, 0)
            };
            let bh = i32::from(NUM_8X8_HIGH[self.b.mi_size as usize]);
            let bw = i32::from(NUM_8X8_WIDE[self.b.mi_size as usize]);
            let (mi_row, mi_col) = (self.b.mi_row as i32, self.b.mi_col as i32);
            let to_top = -((mi_row * 8) * 16) >> sy;
            let to_bottom = (((self.mi_rows as i32 - bh - mi_row) * 8) * 16) >> sy;
            let to_left = -((mi_col * 8) * 16) >> sx;
            let to_right = (((self.mi_cols as i32 - bw - mi_col) * 8) * 16) >> sx;
            let spel_left = (INTERP_EXTEND + ((bw * 8) >> sx)) << 4;
            let spel_right = spel_left - 16;
            let spel_top = (INTERP_EXTEND + ((bh * 8) >> sy)) << 4;
            let spel_bottom = spel_top - 16;
            let cmv = [
                ((2 * mv[0]) >> sy).clamp(to_top - spel_top, to_bottom + spel_bottom),
                ((2 * mv[1]) >> sx).clamp(to_left - spel_left, to_right + spel_right),
            ];
            // Motion vector scaling (8.5.2.3).
            let rf = self.b.ref_frame[ref_list];
            let r = self.refs[(rf - LAST_FRAME) as usize]
                .as_ref()
                .ok_or_else(|| Error::bitstream("missing reference"))?;
            let sc = inter_scale(r.width, r.height, self.h.width, self.h.height)
                .ok_or_else(|| Error::bitstream("reference frame scaled beyond 2:1 / 1:16"))?;
            let (start_x, start_y, step_x, step_y) =
                sc.position(plane > 0, self.ss_x, self.ss_y, x as i64, y as i64, cmv);
            let rp = &r.planes[plane];
            let last_x = ((r.width + sx as u32) >> sx) as i32 - 1;
            let last_y = ((r.height + sy as u32) >> sy) as i32 - 1;
            let refp = inter::RefPlane {
                data: &rp.data,
                stride: rp.stride,
                last_x,
                last_y,
            };
            // A single prediction goes straight into the frame; a compound
            // one's two into the scratch buffer, then averaged.
            let (out, out_stride) = if is_compound {
                (&mut self.pred_buf[ref_list * 64 * 64..][..w * h], w)
            } else {
                let buf = &mut self.planes[plane];
                let at = buf.at(x, y);
                (&mut buf.data[at..], buf.stride)
            };
            inter::predict(
                self.level,
                &mut self.inter_scratch,
                &refp,
                start_x,
                start_y,
                step_x,
                step_y,
                w,
                h,
                self.b.interp_filter,
                self.bit_depth,
                out,
                out_stride,
            );
        }
        if is_compound {
            let buf = &mut self.planes[plane];
            let (p0, p1) = self.pred_buf.split_at(64 * 64);
            let at = buf.at(x, y);
            pixel::avg(
                self.level,
                &p0[..w * h],
                &p1[..w * h],
                w,
                h,
                &mut buf.data[at..],
                buf.stride,
            );
        }
        Ok(())
    }

    fn qindex(&self) -> i32 {
        let seg = self.b.segment_id;
        if self.seg.active(seg, SEG_LVL_ALT_Q) {
            let mut data = i32::from(self.seg.feature_data[seg as usize][SEG_LVL_ALT_Q]);
            if !self.seg.abs_or_delta_update {
                data += self.h.base_q_idx;
            }
            data.clamp(0, 255)
        } else {
            self.h.base_q_idx
        }
    }

    /// The reconstruct process (8.6.2) for the coefficients in `self.coefs`.
    pub(crate) fn reconstruct(
        &mut self,
        plane: usize,
        x: usize,
        y: usize,
        tx_sz: u8,
        tx_type: u8,
        eob: usize,
    ) {
        let bd_idx = ((self.bit_depth - 8) >> 1) as usize;
        let q = self.qindex();
        let (dc_delta, ac_delta) = if plane == 0 {
            (self.h.delta_q_y_dc, 0)
        } else {
            (self.h.delta_q_uv_dc, self.h.delta_q_uv_ac)
        };
        let dc_q = i64::from(DC_QLOOKUP[bd_idx][(q + dc_delta).clamp(0, 255) as usize]);
        let ac_q = i64::from(AC_QLOOKUP[bd_idx][(q + ac_delta).clamp(0, 255) as usize]);
        let n = 2 + u32::from(tx_sz);
        let n0 = 1usize << n;
        // Only the first `eob` positions of the scan can be nonzero.
        let scan = &super::block::scan(tx_sz, tx_type)[..eob];
        let block = &mut self.coefs[..n0 * n0];
        for &p in scan {
            let v = &mut block[p as usize];
            if *v != 0 {
                let qq = if p == 0 { dc_q } else { ac_q };
                let d = i64::from(*v) * qq;
                let d = if tx_sz == TX_32X32 { d / 2 } else { d };
                *v = d.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        }
        let buf = &mut self.planes[plane];
        let (stride, at) = (buf.stride, buf.at(x, y));
        itx::inverse_transform_add(
            self.level,
            block,
            n,
            tx_type,
            self.h.lossless,
            eob,
            self.bit_depth,
            &mut buf.data[at..],
            stride,
        );
        for &p in scan {
            block[p as usize] = 0;
        }
    }
}

#[inline]
fn q2(v: i32) -> i32 {
    (if v < 0 { v - 1 } else { v + 1 }) / 2
}

#[inline]
fn q4(v: i32) -> i32 {
    (if v < 0 { v - 2 } else { v + 2 }) / 4
}
