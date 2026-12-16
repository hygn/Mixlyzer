//! VOLK's SIMD kernels the mixer uses (LGPL-3.0-or-later; the machine picked at run time: SSE / AVX / AVX-512 / NEON),
//! declared the way volk-rs declares its own (the time stretch has its own in stretchrs).

mod ffi {
    use std::os::raw::c_uint;

    // SAFETY: as volk.h declares them: kernel pointers (never null; VOLK writes each over at its first call, made by
    // warm() before the other threads start), the counts unsigned int
    #[link(name = "volk")]
    unsafe extern "C" {
        pub static volk_32f_x2_add_32f: extern "C" fn(out: *mut f32, a: *const f32, b: *const f32, n: c_uint);
        pub static volk_32f_s32f_multiply_32f: extern "C" fn(out: *mut f32, a: *const f32, s: f32, n: c_uint);
    }
}

/// out += b
pub fn add_in(out: &mut [f32], b: &[f32]) {
    assert!(out.len() == b.len());
    let p = out.as_mut_ptr();
    // SAFETY: out and b are b.len() floats (asserted); out read and written in place (the kernel element-wise)
    unsafe { ffi::volk_32f_x2_add_32f(p, p, b.as_ptr(), b.len() as u32) }
}

/// out *= s
pub fn scale_in(out: &mut [f32], s: f32) {
    let p = out.as_mut_ptr();
    // SAFETY: out.len() floats, read and written in place (the kernel element-wise)
    unsafe { ffi::volk_32f_s32f_multiply_32f(p, p, s, out.len() as u32) }
}

/// The machine VOLK runs, its kernels' first calls (the mixer's and the time stretch's) made now, not in the audio
/// path.
pub fn warm() -> String {
    stretchrs::warm();
    let b = [0.5f32; 16];
    let mut m = b;
    add_in(&mut m, &b);
    scale_in(&mut m, 0.5);
    volk::volk_get_machine()
}
