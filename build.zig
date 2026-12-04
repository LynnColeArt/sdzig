const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const sd_module = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });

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

    // Validation harness: compares sdzig UNet output against torch oracle dumps.
    const val_mod = b.createModule(.{
        .root_source_file = b.path("src/validate.zig"),
        .target = target,
        .optimize = .ReleaseSafe,
    });
    val_mod.addImport("sd", sd_module);
    const val_exe = b.addExecutable(.{ .name = "sdzig-validate", .root_module = val_mod });
    b.installArtifact(val_exe);
    const val_run = b.addRunArtifact(val_exe);
    val_run.step.dependOn(b.getInstallStep());
    if (b.args) |args| val_run.addArgs(args);
    const val_step = b.step("validate", "Run UNet validation against torch oracle");
    val_step.dependOn(&val_run.step);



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