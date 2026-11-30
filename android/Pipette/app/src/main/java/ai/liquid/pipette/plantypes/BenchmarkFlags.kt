@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.KeepGeneratedSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// The benchmark-flag wire forms and their resolution: pipette-mgmt's `crates/pipette-plan-types/src/cell/benchmark_flags.rs`, mirrored as
// iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/Cell/BenchmarkFlags.swift`, narrowed to the `llamacpp_apk_pipette` cells. Shared decode
// machinery is `FlagDecoding.kt`.

/**
 * Host-readiness gate settings for a cell, the crate's `ReadinessOverrides`, authored as a nested table (`readiness = { max_wait_secs = 1800 }`).
 *
 * Optional fields, unlike the settings the gate runs with: a block whose fields are unset describes a request, not what happened, so it is never
 * reported as if it had.
 */
@KeepGeneratedSerializer
@Serializable(with = ReadinessOverrides.Serializer::class)
data class ReadinessOverrides(
  /** Override the gate's deadline, in whole seconds. Unset keeps the built-in. The crate's `u64`, so the full unsigned range reads. */
  @SerialName("max_wait_secs") val maxWaitSecs: @Serializable(StrictULong::class) ULong? = null,
  /**
   * Waive the thermal criterion; the CPU-load check still applies. This changes what "ready" means, so a cell run with it is not comparable to a
   * gated one, which is why a plan sets it per cell rather than a device setting waiving it fleet-wide.
   */
  @SerialName("skip_thermal") val skipThermal: @Serializable(StrictBoolean::class) Boolean? = null,
) {
  /** `deny_unknown_fields`, as the crate's block is. */
  object Serializer : KSerializer<ReadinessOverrides> by DenyUnknownFields(generatedSerializer())
}

/**
 * Flat wire form of [BenchmarkFlags], the crate's `BenchmarkFlagRef`: the three axes, required, the attempt timeout, and the readiness block.
 *
 * `http_timeout_seconds` is not declared: it bounds a request to a server, which an in-process engine lacks, so a body authored for another client is
 * refused by name rather than accepted and ignored. The obsolete `bench_timeout_seconds` and `doomloop` are absorbed unread, as on the crate: a job
 * still carrying either key is accepted and the key goes nowhere.
 */
@KeepGeneratedSerializer
@Serializable(with = BenchmarkFlagRef.Serializer::class)
data class BenchmarkFlagRef(
  @SerialName("benchmark_type") val benchmarkType: BenchmarkType,
  @SerialName("runtime_type") val runtimeType: RuntimeType,
  @SerialName("model_type") val modelType: ModelType,
  @SerialName("attempt_timeout_seconds") val attemptTimeoutSeconds: PositiveSeconds? = null,
  val readiness: ReadinessOverrides? = null,
  val repetitions: PositiveCount? = null,
) {
  /** Flatten resolved flags back onto their cell: the crate's `From<BenchmarkFlags>`. */
  constructor(
    flags: BenchmarkFlags
  ) : this(flags.axes.benchmark, flags.axes.runtime, flags.axes.model, flags.attemptTimeoutSeconds, flags.readiness, flags.repetitions)

  /**
   * The variant this triple names: the crate's `TryFrom<BenchmarkFlagRef>`, narrowed to the cells this app runs. The timing cells carry both the
   * attempt limit and the readiness gate; `max_memory_usage` carries the attempt limit alone; `eval` has no variant.
   */
  fun resolve(): BenchmarkFlags {
    val axes = FlagAxes(benchmarkType, runtimeType, modelType)
    val variant = BenchmarkFlags.APK_VARIANTS[axes] ?: throw BenchmarkFlagsError.NoSuchCombination(axes)
    return variant(attemptTimeoutSeconds, readiness, repetitions)
  }

  /** `deny_unknown_fields`, with the obsolete `bench_timeout_seconds` and `doomloop` absorbed as the crate absorbs them. */
  object Serializer : KSerializer<BenchmarkFlagRef> by DenyUnknownFields(generatedSerializer(), absorbed = setOf("bench_timeout_seconds", "doomloop"))
}

/** Resolving a [BenchmarkFlagRef] failed: the crate's `BenchmarkFlagsError`. */
sealed class BenchmarkFlagsError(message: String) : IllegalArgumentException(message) {
  class NoSuchCombination(val axes: FlagAxes) :
    BenchmarkFlagsError("no benchmark flags defined for ${axes.model.wire} running ${axes.benchmark.wire} on ${axes.runtime.wire}")

  class KnobNotAllowed(val knob: String, val axes: FlagAxes) :
    BenchmarkFlagsError("$knob is not a valid benchmark flag for ${axes.model.wire} running ${axes.benchmark.wire} on ${axes.runtime.wire}")
}

/**
 * The resolved `BenchmarkFlags` variant for an Android cell: the crate's, narrowed to `llamacpp_apk_pipette`. The timing cells carry the attempt
 * limit and the readiness gate; the memory cell carries the attempt limit alone. Every desktop and iOS variant is left out: a claim naming one is for
 * a runtime this device cannot be.
 */
sealed interface BenchmarkFlags {
  /** The `(benchmark, runtime, model)` triple this variant belongs to: the crate's `axes()`. */
  val axes: FlagAxes

  /** The limit on one attempt, in whole seconds: the crate's `attempt_timeout`. Null keeps the default. */
  val attemptTimeoutSeconds: PositiveSeconds?

  val readiness: ReadinessOverrides?

  /** The measured reps: the crate's `repetitions`. Null keeps the default. */
  val repetitions: PositiveCount?

  /** Whether this entry applies to a cell running `benchmark` on `runtime` with `model`, all three axes matching: the crate's `matches`. */
  fun matches(benchmark: BenchmarkType, runtime: Runtime, model: Model): Boolean =
    axes == FlagAxes(benchmark, RuntimeType.of(runtime), ModelType.of(model))

  /**
   * The knobs alone as JSON, axes removed: the crate's `submission_value`. This is what a result carries as `benchmark_flags`, and it is how a gated
   * run is told apart from one that waived the thermal criterion.
   */
  fun submissionValue(): String = submissionValue(PlanJson.encodeToJsonElement(BenchmarkFlagRef.serializer(), BenchmarkFlagRef(this)))

  data class PrefillThroughputLlamacppApkPipetteGgufText(
    override val attemptTimeoutSeconds: PositiveSeconds? = null,
    override val readiness: ReadinessOverrides? = null,
    override val repetitions: PositiveCount? = null,
  ) : BenchmarkFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.PREFILL_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class DecodeThroughputLlamacppApkPipetteGgufText(
    override val attemptTimeoutSeconds: PositiveSeconds? = null,
    override val readiness: ReadinessOverrides? = null,
    override val repetitions: PositiveCount? = null,
  ) : BenchmarkFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.DECODE_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class EndToEndLatencyLlamacppApkPipetteGgufText(
    override val attemptTimeoutSeconds: PositiveSeconds? = null,
    override val readiness: ReadinessOverrides? = null,
    override val repetitions: PositiveCount? = null,
  ) : BenchmarkFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.END_TO_END_LATENCY, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)
  }

  data class VlThroughputLlamacppApkPipetteGgufVision(
    override val attemptTimeoutSeconds: PositiveSeconds? = null,
    override val readiness: ReadinessOverrides? = null,
    override val repetitions: PositiveCount? = null,
  ) : BenchmarkFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.VL_THROUGHPUT, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_VISION)
  }

  data class MaxMemoryUsageLlamacppApkPipetteGgufText(override val attemptTimeoutSeconds: PositiveSeconds? = null) : BenchmarkFlags {
    override val axes: FlagAxes
      get() = FlagAxes(BenchmarkType.MAX_MEMORY_USAGE, RuntimeType.LLAMACPP_APK_PIPETTE, ModelType.GGUF_TEXT)

    override val readiness: ReadinessOverrides?
      get() = null

    override val repetitions: PositiveCount?
      get() = null
  }

  companion object {
    /** Each apk variant by the triple it is keyed on: the arms of [BenchmarkFlagRef.resolve], one table so a variant and its axes cannot disagree. */
    internal val APK_VARIANTS: Map<FlagAxes, (PositiveSeconds?, ReadinessOverrides?, PositiveCount?) -> BenchmarkFlags> =
      listOf<(PositiveSeconds?, ReadinessOverrides?, PositiveCount?) -> BenchmarkFlags>(
          ::PrefillThroughputLlamacppApkPipetteGgufText,
          ::DecodeThroughputLlamacppApkPipetteGgufText,
          ::EndToEndLatencyLlamacppApkPipetteGgufText,
          ::VlThroughputLlamacppApkPipetteGgufVision,
          { attemptTimeoutSeconds, readiness, repetitions ->
            val variant = MaxMemoryUsageLlamacppApkPipetteGgufText(attemptTimeoutSeconds)
            if (readiness != null) throw BenchmarkFlagsError.KnobNotAllowed("readiness", variant.axes)
            if (repetitions != null) throw BenchmarkFlagsError.KnobNotAllowed("repetitions", variant.axes)
            variant
          },
        )
        .let { variants -> uniquelyKeyed(variants) { it(null, null, null).axes } }
  }
}
