//! DDIM and DPM-Solver++(2M) samplers with the scaled-linear beta schedule (SD1.5 / diffusers convention).
//!
//! DDIM update (deterministic, eta=0):
//!   x_{t-1} = sqrt(alpha_prev) * x0_pred
//!           + sqrt(1 - alpha_prev) * eps_pred
//! where x0_pred = (x_t - sqrt(1-alpha_t) * eps) / sqrt(alpha_t)
//! Combining: x_{t-1} = sqrt(alpha_prev)*((x_t - sqrt(1-alpha_t)*eps)/sqrt(alpha_t))
//!                     + sqrt(1-alpha_prev)*eps
//!           = (sqrt(alpha_prev/alpha_t)) * x_t
//!             + (sqrt(1-alpha_prev) - sqrt(alpha_prev)*sqrt(1-alpha_t)/sqrt(alpha_t)) * eps
//!
//! Scaled-linear betas (SD1.5), verified against the real SD1.5
//! scheduler_config.json (beta_start=0.00085, beta_end=0.012,
//! beta_schedule="scaled_linear"):
//!   betas = linspace(sqrt(beta_start), sqrt(beta_end), T) ** 2
//! (diffusers computes the sqrt-then-square form, not a plain linspace —
//!  see schedulers/scheduling_ddim.py).

const std = @import("std");

pub const num_train_timesteps: usize = 1000;
pub const beta_start: f32 = 0.00085;
pub const beta_end: f32 = 0.012;

pub const Schedule = struct {
    betas: [num_train_timesteps]f32,
    alphas_cumprod: [num_train_timesteps]f32,

    pub fn initScaledLinear() Schedule {
        var s: Schedule = undefined;
        var ac: f32 = 1.0;
        const sqrt_start = @sqrt(beta_start);
        const sqrt_end = @sqrt(beta_end);
        for (0..num_train_timesteps) |t| {
            const frac = @as(f32, @floatFromInt(t)) / @as(f32, @floatFromInt(num_train_timesteps - 1));
            const lin = sqrt_start + frac * (sqrt_end - sqrt_start);
            s.betas[t] = lin * lin;
            ac *= 1.0 - s.betas[t];
            s.alphas_cumprod[t] = ac;
        }
        return s;
    }
};

/// Deterministic PRNG (xoshiro128** style) seeded by caller.
pub const Rng = struct {
    state: [4]u32,

    pub fn init(seed: u64) Rng {
        // splitmix64 to fill state
        var z = seed;
        var state: [4]u32 = undefined;
        for (&state) |*s| {
            z +%= 0x9E3779B97F4A7C15;
            var zz = z;
            zz = (zz ^ (zz >> 30)) *% 0xBF58476D1CE4E5B9;
            zz = (zz ^ (zz >> 27)) *% 0x94D049BB133111EB;
            zz = zz ^ (zz >> 31);
            s.* = @truncate(zz);
        }
        return .{ .state = state };
    }

    pub fn nextU32(self: *Rng) u32 {
        const result = std.math.rotl(u32, self.state[1] *% 5, 7) *% 9;
        const t = self.state[1] << 9;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = std.math.rotl(u32, self.state[3], 11);
        return result;
    }

    /// Standard normal via Box-Muller.
    pub fn nextNormal(self: *Rng) f32 {
        const u1v = (@as(f32, @floatFromInt(self.nextU32())) + 1.0) / 4294967297.0;
        const u2v = @as(f32, @floatFromInt(self.nextU32())) / 4294967296.0;
        return @sqrt(-2.0 * @log(u1v)) * @cos(2.0 * std.math.pi * u2v);
    }
};

/// Fill buffer with standard normal noise.
pub fn fillNoise(rng: *Rng, buf: []f32) void {
    for (buf) |*v| v.* = rng.nextNormal();
}

/// DDIM step. x: current latent [n], eps: model prediction [n], out: next latent [n].
/// `t` and `prev_t` are the current and previous timestep indices (0..999).
/// When `prev_t` is >= n (i.e. the previous step would go below 0), the
/// previous alpha_cumprod is taken as `final_alpha_cumprod` (= alphas_cumprod[0]),
/// matching diffusers DDIMScheduler.step with set_alpha_to_one=False.
pub fn ddimStep(
    schedule: *const Schedule,
    x: []const f32,
    eps: []const f32,
    t: usize,
    prev_t: usize,
    out: []f32,
) void {
    const alpha_t = schedule.alphas_cumprod[t];
    const alpha_prev = if (prev_t < num_train_timesteps) schedule.alphas_cumprod[prev_t] else schedule.alphas_cumprod[0];
    const sqrt_alpha_t = @sqrt(alpha_t);
    const sqrt_one_minus_alpha_t = @sqrt(1.0 - alpha_t);
    const sqrt_alpha_prev = @sqrt(alpha_prev);
    const sqrt_one_minus_alpha_prev = @sqrt(1.0 - alpha_prev);

    for (x, eps, out) |xi, ei, *oi| {
        // x0_pred = (x - sqrt(1-a_t) * eps) / sqrt(a_t)
        const x0 = (xi - sqrt_one_minus_alpha_t * ei) / sqrt_alpha_t;
        oi.* = sqrt_alpha_prev * x0 + sqrt_one_minus_alpha_prev * ei;
    }
}

/// DDIM retains the original leading grid. Both trailing variants start at 999.
pub const Sampler = enum {
    ddim,
    ddim_trailing,
    dpmpp,

    pub fn timestep(self: Sampler, steps: usize, index: usize) usize {
        if (self == .ddim) return (steps - 1 - index) * (num_train_timesteps / steps) + 1;
        // NumPy arange(start, stop, step) uses (start + step) - start as
        // its floating-point increment. Round ties to even as in Diffusers.
        const start: f64 = num_train_timesteps;
        const increment = (start - start / @as(f64, @floatFromInt(steps))) - start;
        const value = start + @as(f64, @floatFromInt(index)) * increment;
        const floor: usize = @intFromFloat(@floor(value));
        const fraction = value - @floor(value);
        return floor + @intFromBool(fraction > 0.5 or (fraction == 0.5 and floor % 2 == 1)) - 1;
    }
};

const NoiseLevel = struct {
    alpha: f32,
    sigma: f32,
    lambda: f32,

    fn at(schedule: *const Schedule, t: usize) NoiseLevel {
        const ac = schedule.alphas_cumprod[t];
        const ratio = @sqrt((1 - ac) / ac);
        const alpha = 1 / @sqrt(1 + ratio * ratio);
        const sigma = ratio * alpha;
        return .{ .alpha = alpha, .sigma = sigma, .lambda = @log(alpha) - @log(sigma) };
    }
};

/// Deterministic DPM-Solver++(2M), epsilon prediction, midpoint update and
/// terminal sigma zero. Create a fresh history for each denoising trajectory.
pub const DpmppHistory = struct {
    previous_x0: []f32,
    previous_lambda: ?f32 = null,

    pub fn step(self: *DpmppHistory, schedule: *const Schedule, x: []f32, eps: []const f32, t: usize, next: ?usize) void {
        const current = NoiseLevel.at(schedule, t);
        const next_t = next orelse {
            for (x, eps) |*v, e| v.* = (v.* - current.sigma * e) / current.alpha;
            return;
        };
        const target = NoiseLevel.at(schedule, next_t);
        const h = target.lambda - current.lambda;
        const sample_weight = target.sigma / current.sigma;
        const prediction_weight = target.alpha * (1 - @exp(-h));
        const correction: f32 = if (self.previous_lambda) |prev| 0.5 * prediction_weight * h / (current.lambda - prev) else 0;
        for (x, eps, self.previous_x0) |*v, e, *old| {
            const x0 = (v.* - current.sigma * e) / current.alpha;
            const delta = if (self.previous_lambda != null) x0 - old.* else 0;
            v.* = sample_weight * v.* + prediction_weight * x0 + correction * delta;
            old.* = x0;
        }
        self.previous_lambda = current.lambda;
    }
};

test "trailing DPM++ midpoint trajectory matches Diffusers" {
    const schedule = Schedule.initScaledLinear();
    const grid = [_]usize{ 999, 916, 832, 749, 666, 582, 499, 416, 332, 249, 166, 82 };
    const expected = [_]f32{ 0.6014721, 0.9806900, 1.4365613, 1.9653012, 2.5545621, 3.1615224, 3.7589562, 4.3195906, 4.8012018, 5.1896138, 5.4735498, 5.6131120 };
    var x = [_]f32{0.3};
    var old: [1]f32 = undefined;
    var solver = DpmppHistory{ .previous_x0 = &old };
    for (grid, expected, 0..) |t, target, i| {
        try std.testing.expectEqual(t, Sampler.dpmpp.timestep(grid.len, i));
        const e = 0.05 * (@as(f32, @floatFromInt(i)) - 4);
        solver.step(&schedule, &x, &.{e}, t, if (i + 1 < grid.len) grid[i + 1] else null);
        try std.testing.expectApproxEqAbs(target, x[0], 1e-5);
    }
    try std.testing.expectEqual(937, Sampler.ddim_trailing.timestep(16, 1));
    try std.testing.expectEqual(811, Sampler.ddim_trailing.timestep(16, 3));
}

test "DPM++ starts with empty history on strength-selected suffixes and one-step runs" {
    const schedule = Schedule.initScaledLinear();
    var old = [_]f32{std.math.nan(f32)};
    var solver = DpmppHistory{ .previous_x0 = &old };
    var x = [_]f32{0.3};
    solver.step(&schedule, &x, &.{0.17}, 166, 82);
    try std.testing.expectApproxEqAbs(0.28920493, x[0], 1e-6);
    solver.step(&schedule, &x, &.{0.17}, 82, null);
    try std.testing.expectApproxEqAbs(0.25068843, x[0], 1e-6);

    solver = .{ .previous_x0 = &old };
    x[0] = 0.3;
    solver.step(&schedule, &x, &.{0.17}, Sampler.dpmpp.timestep(1, 0), null);
    try std.testing.expectApproxEqAbs(1.9101561, x[0], 1e-5);
}

// ---------- tests ----------

test "schedule monotonic and bounded" {
    const s = Schedule.initScaledLinear();
    try std.testing.expect(s.betas[0] > 0);
    try std.testing.expect(s.betas[999] < s.betas[0] + 0.021);
    // alphas_cumprod decreasing
    for (1..num_train_timesteps) |t| {
        try std.testing.expect(s.alphas_cumprod[t] < s.alphas_cumprod[t - 1]);
    }
    try std.testing.expect(s.alphas_cumprod[0] > 0.999);
    // With beta_end=0.012 (real SD1.5), alphas_cumprod[999] ~ 0.00466 (not < 0.001).
    try std.testing.expect(s.alphas_cumprod[999] < 0.01);
}

test "scaled_linear betas match diffusers golden values" {
    // diffusers scaled_linear: betas = linspace(sqrt(0.00085), sqrt(0.012), 1000)**2
    const sqrt_start = @sqrt(0.00085);
    const sqrt_end = @sqrt(0.012);
    const s = Schedule.initScaledLinear();
    // t=0 -> beta_start
    try std.testing.expectApproxEqAbs(0.00085, s.betas[0], 1e-6);
    // t=999 -> beta_end
    try std.testing.expectApproxEqAbs(0.012, s.betas[999], 1e-6);
    // t=499 -> frac = 499/999; lin = sqrt_start + frac*(sqrt_end - sqrt_start); beta = lin^2
    const frac = @as(f32, @floatFromInt(499)) / @as(f32, @floatFromInt(num_train_timesteps - 1));
    const lin = sqrt_start + frac * (sqrt_end - sqrt_start);
    try std.testing.expectApproxEqAbs(lin * lin, s.betas[499], 1e-6);
}

test "ddim step with zero eps keeps x scaled" {
    const s = Schedule.initScaledLinear();
    const x = [_]f32{ 1.0, -2.0 };
    const eps = [_]f32{ 0.0, 0.0 };
    var out = [_]f32{0} ** 2;
    ddimStep(&s, &x, &eps, 500, 499, &out);
    // with eps=0: x0 = x/sqrt(a_t); out = sqrt(a_prev)*x0 = x*sqrt(a_prev/a_t)
    const ratio = @sqrt(s.alphas_cumprod[499] / s.alphas_cumprod[500]);
    try std.testing.expectApproxEqAbs(x[0] * ratio, out[0], 1e-5);
    try std.testing.expectApproxEqAbs(x[1] * ratio, out[1], 1e-5);
}

test "rng produces varied normals" {
    var rng = Rng.init(42);
    var sum: f32 = 0;
    var sq: f32 = 0;
    for (0..1000) |_| {
        const v = rng.nextNormal();
        sum += v;
        sq += v * v;
    }
    const mean = sum / 1000;
    const var_ = sq / 1000 - mean * mean;
    // mean ~ 0, var ~ 1 for standard normal
    try std.testing.expect(@abs(mean) < 0.2);
    try std.testing.expect(@abs(var_ - 1.0) < 0.3);
}

test "fillNoise fills buffer" {
    var rng = Rng.init(7);
    var buf = [_]f32{0} ** 16;
    fillNoise(&rng, &buf);
    var nonzero = false;
    for (buf) |v| {
        if (v != 0) nonzero = true;
        try std.testing.expect(std.math.isFinite(v));
    }
    try std.testing.expect(nonzero);
}
