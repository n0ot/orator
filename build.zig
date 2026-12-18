const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug symbols from libraries and executables") orelse (optimize != .debug);

    const options = b.addOptions();
    options.addOption(bool, "unicode_names", b.option(bool, "unicode-names", "Include Unicode character names for key echo") orelse true);
    options.addOption(bool, "learned_spelling", true);
    options.addOption(bool, "productive_word_rules", false);
    const WeakWords = enum { none, timing, reduced, budget, contextual };
    options.addOption(WeakWords, "klatt_weak_words", .none);
    options.addOption(bool, "klatt_compact_comma", false);
    options.addOption(bool, "klatt_comma_rime", false);
    options.addOption(bool, "klatt_comma_cadence", false);
    options.addOption(bool, "klatt_comma_register", false);
    options.addOption(bool, "klatt_and_coda_join", false);
    options.addOption(bool, "klatt_context_codas", false);

    const cedar_weights = b.createModule(.{
        .root_source_file = b.path("voices/cedar/orator_cedar.bin"),
    });
    const cedar_dict = b.createModule(.{
        .root_source_file = b.path("voices/cedar/compact.ovox"),
    });

    const orator_mod = b.addModule("orator", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .pic = true,
        .strip = strip,
        .imports = &.{
            .{ .name = "orator_cedar_bin", .module = cedar_weights },
            .{ .name = "compact_ovox", .module = cedar_dict },
        },
    });
    orator_mod.addOptions("orator_options", options);

    // 1. Self-contained, zero-libc shared library (liborator.dylib / liborator.so / orator.dll)
    const shared_lib = b.addLibrary(.{
        .name = "orator",
        .linkage = .dynamic,
        .root_module = orator_mod,
    });
    shared_lib.installHeader(b.path("include/orator.h"), "orator.h");
    b.installArtifact(shared_lib);

    // 2. Static C-ABI library (liborator.a / orator.lib)
    const static_lib = b.addLibrary(.{
        .name = "orator",
        .linkage = .static,
        .root_module = orator_mod,
    });
    b.installArtifact(static_lib);

    // 3. CLI executable (orator)
    const exe = b.addExecutable(.{
        .name = "orator",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .imports = &.{.{ .name = "orator", .module = orator_mod }},
        }),
    });
    b.installArtifact(exe);

    // 4. WebAssembly browser build (`zig build wasm`) -> zig-out/bin/orator.wasm
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
        .cpu_features_add = std.Target.wasm.featureSet(&.{
            .simd128,
            .bulk_memory,
            .nontrapping_fptoint,
            .sign_ext,
            .mutable_globals,
        }),
    });
    const wasm_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = wasm_target,
        .optimize = .fast,
        .strip = true,
        .imports = &.{
            .{ .name = "orator_cedar_bin", .module = cedar_weights },
            .{ .name = "compact_ovox", .module = cedar_dict },
        },
    });
    wasm_mod.addOptions("orator_options", options);
    const wasm_bin = b.addExecutable(.{
        .name = "orator",
        .root_module = wasm_mod,
    });
    wasm_bin.entry = .disabled;
    wasm_bin.rdynamic = true;
    const wasm_step = b.step("wasm", "Build self-contained WebAssembly module (orator.wasm)");
    wasm_step.dependOn(&b.addInstallArtifact(wasm_bin, .{}).step);

    // 5. Unit & end-to-end tests (`zig build test`)
    const unit_tests = b.addTest(.{
        .root_module = orator_mod,
    });
    const run_tests = b.addRunArtifact(unit_tests);
    const test_step = b.step("test", "Run Orator end-to-end synthesis and G2P tests");
    test_step.dependOn(&run_tests.step);
}
