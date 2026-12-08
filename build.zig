const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    // Default to ReleaseFast: the conv/attention kernels are compute-bound and
    // Debug mode is ~20-50x slower. Override with -Doptimize=Debug if needed.
    const optimize = b.option(
        std.builtin.OptimizeMode,
        "optimize",
        "Prioritize performance, safety, or binary size",
    ) orelse .ReleaseFast;

    const sd_module = b.addModule("sd", .{
        .link_libc = true,
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

    if (b.option(bool, "opencl", "Build the optional OpenCL GPU plugin") orelse false) {
        const native = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true });
        native.addCSourceFile(.{ .file = b.path("src/gpu/opencl.c") });
        native.linkSystemLibrary("OpenCL", .{});
        b.installArtifact(b.addLibrary(.{ .name = "sdzig-opencl", .linkage = .dynamic, .root_module = native }));
    }

    const lib = b.addLibrary(.{
        .name = "sdzig",
        .root_module = sd_module,
    });
    b.installArtifact(lib);

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
    });
    exe_mod.addImport("sd", sd_module);
    const exe = b.addExecutable(.{ .name = "sdzig", .root_module = exe_mod });
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_cmd.addArgs(args);
    const run_step = b.step("run", "Run the text2img CLI");
    run_step.dependOn(&run_cmd.step);

    // Demo application: interactive text-to-image generation.
    const demo_mod = b.createModule(.{
        .root_source_file = b.path("src/demo.zig"),
        .target = target,
        .optimize = optimize,
    });
    demo_mod.addImport("sd", sd_module);
    const demo_exe = b.addExecutable(.{ .name = "sdzig-demo", .root_module = demo_mod });
    b.installArtifact(demo_exe);

    const run_demo_cmd = b.addRunArtifact(demo_exe);
    run_demo_cmd.step.dependOn(b.getInstallStep());
    if (b.args) |args| run_demo_cmd.addArgs(args);
    const run_demo_step = b.step("run-demo", "Run the interactive demo");
    run_demo_step.dependOn(&run_demo_cmd.step);

    // Validation harness: compares sdzig UNet output against torch oracle dumps.
    const val_mod = b.createModule(.{
        .root_source_file = b.path("src/validate.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    val_mod.addImport("sd", sd_module);
    const val_exe = b.addExecutable(.{ .name = "sdzig-validate", .root_module = val_mod });
    b.installArtifact(val_exe);

    const consumer = b.addExecutable(.{ .name = "sdzig-consumer", .root_module = b.createModule(.{
        .root_source_file = b.path("tests/consumer.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    consumer.root_module.addImport("sd", sd_module);
    const run_consumer = b.addRunArtifact(consumer);
    if (b.args) |args| run_consumer.addArgs(args);
    b.step("integration", "Check Context reuse, cancellation and ownership with real weights").dependOn(&run_consumer.step);

    const bench = b.addExecutable(.{ .name = "sdzig-bench", .root_module = b.createModule(.{
        .root_source_file = b.path("tests/bench.zig"),
        .target = target,
        .optimize = optimize,
    }) });
    bench.root_module.addImport("sd", sd_module);
    const run_bench = b.addRunArtifact(bench);
    if (b.args) |args| run_bench.addArgs(args);
    b.step("benchmark", "Time the first and repeat four-step SD 1.5 image").dependOn(&run_bench.step);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);
}
