//! A minimal complex-number type.
//!
//! This implements the necessary parts of `num-complex`. This is necessary for compiling to
//! SPIR-V.

#[cfg(not(feature = "std"))]
use num_traits::Float;

use core::ops::{Add, Div, Mul, Sub};

/// A complex number `re + i·im`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}

impl Complex {
    pub const ZERO: Complex = Complex::new(0.0, 0.0);
    pub const ONE: Complex = Complex::new(1.0, 0.0);

    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Builds `r·(cos θ + i·sin θ)`.
    pub fn from_polar(r: f32, theta: f32) -> Self {
        let (sin, cos) = theta.sin_cos();
        Self::new(r * cos, r * sin)
    }

    /// The squared magnitude, `re² + im²`.
    pub fn norm_sqr(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    /// Scales both components by a real factor.
    pub fn scale(self, factor: f32) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }

    /// Raises to a non-negative integer power.
    pub fn powi(self, exp: i32) -> Self {
        let mut acc = Complex::ONE;
        let mut i = 0;
        while i < exp {
            acc = acc * self;
            i += 1;
        }
        acc
    }

    /// The principal complex square root.
    pub fn sqrt(self) -> Self {
        if self.im == 0.0 {
            if self.re >= 0.0 {
                Self::new(self.re.sqrt(), 0.0)
            } else {
                Self::new(0.0, (-self.re).sqrt())
            }
        } else {
            let norm = self.norm_sqr().sqrt();
            let re = ((norm + self.re) * 0.5).sqrt();
            let im = ((norm - self.re) * 0.5).sqrt();
            Self::new(re, if self.im < 0.0 { -im } else { im })
        }
    }
}

impl From<f32> for Complex {
    fn from(re: f32) -> Self {
        Self::new(re, 0.0)
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, rhs: Complex) -> Complex {
        Complex::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, rhs: Complex) -> Complex {
        Complex::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, rhs: Complex) -> Complex {
        Complex::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    type Output = Complex;
    fn div(self, rhs: Complex) -> Complex {
        let denom = rhs.norm_sqr();
        Complex::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }
}

impl Mul<f32> for Complex {
    type Output = Complex;
    fn mul(self, rhs: f32) -> Complex {
        self.scale(rhs)
    }
}

impl Div<Complex> for f32 {
    type Output = Complex;
    fn div(self, rhs: Complex) -> Complex {
        Complex::from(self) / rhs
    }
}
