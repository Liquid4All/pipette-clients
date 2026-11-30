package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonEncoder

// The sampling an entry may pin: pipette-mgmt's `crates/pipette-plan-types/src/benchmark/sampling.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Benchmark/Sampling.swift`. Each knob validates at construction and on decode, as the crate's `nutype`s do, so an
// out-of-range pin fails where the entry is read, never later in a request. Beside them, [Sampling], what one eval cell runs under.

private const val TEMPERATURE_MAX = 2.0
private const val UNIT_MAX = 1.0

/** `u32::MAX`, the crate's seed cap and the bound a repeat suffix parses to (`Benchmark.kt`). */
internal const val U32_MAX = 4_294_967_295L

/**
 * The crate's `positive_zero`: a `-0.0` passes a `>= 0.0` bound but prints, and so hashes, apart from `0.0`, so it is stored as `0.0`. A `NaN` fails
 * the range check like any value outside the bounds, as the crate's `finite` refuses it.
 */
private fun checkedUnit(field: String, value: Double, max: Double): Double =
  if (value >= 0.0 && value <= max) {
    if (value == 0.0) 0.0 else value
  } else {
    throw ModelError.OutOfRange("$field $value is outside 0.0...$max")
  }

private fun checkedLong(field: String, value: Long, max: Long): Long =
  if (value in 0..max) value else throw ModelError.OutOfRange("$field $value is outside 0...$max")

/**
 * The JSON encoder a knob writes to, refused for any other format as the strict decoders refuse any other decoder: a knob read only from JSON is
 * written only to it, so no format can carry a value the crate would read differently.
 */
internal fun jsonEncoder(encoder: Encoder): JsonEncoder =
  encoder as? JsonEncoder ?: throw SerializationException("plan types are written as JSON only")

/** A bare number on the wire, read through `construct` so the bound runs on every decode. */
private fun <T> doubleKnobSerializer(name: String, construct: (Double) -> T, raw: (T) -> Double): KSerializer<T> =
  object : KSerializer<T> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.$name", PrimitiveKind.DOUBLE)

    override fun deserialize(decoder: Decoder): T = decodeChecked { construct(decodeJsonDouble(decoder)) }

    override fun serialize(encoder: Encoder, value: T) = jsonEncoder(encoder).encodeDouble(raw(value))
  }

/** Sampling temperature: the crate's `SamplingTemperature`, `0.0` (greedy) to `2.0`, the most the OpenAI-compatible servers accept. */
@Serializable(with = SamplingTemperature.Serializer::class)
@ConsistentCopyVisibility
data class SamplingTemperature private constructor(val value: Double) {
  override fun toString(): String = value.toString()

  companion object {
    /** Greedy decoding, the crate's `greedy()` and its `Default`. */
    val GREEDY: SamplingTemperature = SamplingTemperature(0.0)

    fun of(value: Double): SamplingTemperature = SamplingTemperature(checkedUnit("parameter_temperature", value, TEMPERATURE_MAX))

    /** `value`, or [GREEDY] when it is out of range: the crate's `try_new(…).unwrap_or_default()`, as iOS's `try? … ?? .greedy`. */
    fun ofOrGreedy(value: Double): SamplingTemperature = if (value >= 0.0 && value <= TEMPERATURE_MAX) of(value) else GREEDY
  }

  object Serializer : KSerializer<SamplingTemperature> by doubleKnobSerializer("SamplingTemperature", ::of, SamplingTemperature::value)
}

/** Nucleus-sampling mass: the crate's `TopP`, bounded to the `[0.0, 1.0]` every runtime here accepts. */
@Serializable(with = TopP.Serializer::class)
@ConsistentCopyVisibility
data class TopP private constructor(val value: Double) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Double): TopP = TopP(checkedUnit("parameter_top_p", value, UNIT_MAX))
  }

  object Serializer : KSerializer<TopP> by doubleKnobSerializer("TopP", ::of, TopP::value)
}

/** Minimum-probability cutoff relative to the most likely token: the crate's `MinP`, `[0.0, 1.0]`; `0` disables it. */
@Serializable(with = MinP.Serializer::class)
@ConsistentCopyVisibility
data class MinP private constructor(val value: Double) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Double): MinP = MinP(checkedUnit("parameter_min_p", value, UNIT_MAX))
  }

  object Serializer : KSerializer<MinP> by doubleKnobSerializer("MinP", ::of, MinP::value)
}

/** Presence penalty: the crate's `PresencePenalty`, bounded to `[-2.0, 2.0]`; `0.0` disables it. */
@Serializable(with = PresencePenalty.Serializer::class)
@ConsistentCopyVisibility
data class PresencePenalty private constructor(val value: Double) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Double): PresencePenalty =
      if (value >= -TEMPERATURE_MAX && value <= TEMPERATURE_MAX) {
        PresencePenalty(if (value == 0.0) 0.0 else value)
      } else {
        throw ModelError.OutOfRange("parameter_presence_penalty $value is outside -$TEMPERATURE_MAX...$TEMPERATURE_MAX")
      }
  }

  object Serializer : KSerializer<PresencePenalty> by doubleKnobSerializer("PresencePenalty", ::of, PresencePenalty::value)
}

/** llama.cpp's repeat penalty: the crate's `RepeatPenalty`, `(0.0, 2.0]`; `0.0` is refused and `1.0` disables it. */
@Serializable(with = RepeatPenalty.Serializer::class)
@ConsistentCopyVisibility
data class RepeatPenalty private constructor(val value: Double) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Double): RepeatPenalty =
      if (value > 0.0 && value <= TEMPERATURE_MAX) {
        RepeatPenalty(value)
      } else {
        throw ModelError.OutOfRange("parameter_repeat_penalty $value is outside (0.0, $TEMPERATURE_MAX]")
      }
  }

  object Serializer : KSerializer<RepeatPenalty> by doubleKnobSerializer("RepeatPenalty", ::of, RepeatPenalty::value)
}

/**
 * Tokens the top-k cut keeps: the crate's `TopK`, signed to match the wire and the warehouse column. `0` disables it, which is how an entry turns off
 * a runtime's own default (llama.cpp ships `40`).
 */
@Serializable(with = TopK.Serializer::class)
@ConsistentCopyVisibility
data class TopK private constructor(val value: Int) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Long): TopK = TopK(checkedLong("parameter_top_k", value, Int.MAX_VALUE.toLong()).toInt())
  }

  object Serializer : KSerializer<TopK> by boundedIntegerSerializer("TopK", PrimitiveKind.LONG, ::of, { it.value.toLong() })
}

/** The base seed an entry pins: the crate's `SamplingSeed`, capped at `u32::MAX`, llama.cpp's seed width, since no device could honor a wider one. */
@Serializable(with = SamplingSeed.Serializer::class)
@ConsistentCopyVisibility
data class SamplingSeed private constructor(val value: Long) {
  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Long): SamplingSeed = SamplingSeed(checkedLong("parameter_seed", value, U32_MAX))
  }

  object Serializer : KSerializer<SamplingSeed> by boundedIntegerSerializer("SamplingSeed", PrimitiveKind.LONG, ::of, SamplingSeed::value)
}

/**
 * How a `vlm_eval` entry that pins `parameter_seed` derives each sample's seed from it: the crate's `SeedRule`. Absent, the base seed offset by the
 * repeat index, the rule every eval began with; an entry opts in to [PER_SAMPLE_SHA256].
 */
@Serializable
enum class SeedRule {
  @SerialName("per_sample_sha256") PER_SAMPLE_SHA256
}

/**
 * The sampling one eval cell runs under: `pipette-ops`' `eval_cell::Sampling`, as iOS mirrors it in `ios/Pipette/Pipette/Ops/EvalCell.swift`. The
 * temperature is always resolved, the entry's pin else the eval id's rule; a cut the entry left unpinned stays null, so the engine's own default
 * still decides.
 *
 * An ops type, not a plan-types one: it is parked in this wire package beside the knobs it holds until the engine wiring (#1759) gives it a home
 * there, since moving it now would only churn that change.
 */
class Sampling
private constructor(
  val temperature: SamplingTemperature,
  val topP: TopP?,
  val topK: TopK?,
  val minP: MinP?,
  /** Held for [seedFor]: a repeat (`<id>#k`) draws with the base seed offset by `k`; a bare id, or a suffix that is no count, draws the base seed. */
  private val benchmark: EvalBenchmark,
) {
  /** The seed `sampleId` draws with, or null when the entry pins none: [EvalBenchmark.sampleSeed]. */
  fun seedFor(sampleId: String): Long? = benchmark.sampleSeed(sampleId)

  companion object {
    fun fromBenchmark(benchmark: EvalBenchmark): Sampling =
      Sampling(benchmark.samplingTemperature(), benchmark.parameterTopP, benchmark.parameterTopK, benchmark.parameterMinP, benchmark)
  }
}
