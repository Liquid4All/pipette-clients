package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder

// The eval a benchmark names: pipette-mgmt's `crates/pipette-plan-types/src/benchmark/eval_id.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Benchmark/EvalId.swift`.

/**
 * The evals the scoring backend can score: the crate's `KnownEvalId`, spelled exactly as `pipette-scores` spells them. `math_500` is spelled
 * explicitly because a mechanical `snake_case` of the name would give `math500`.
 */
enum class KnownEvalId(val wire: String) {
  IFBENCH("ifbench"),
  IFSTRUCT("ifstruct"),
  GPQA_DIAMOND("gpqa_diamond"),
  MATH_500("math_500");

  /**
   * Sampling temperature for this eval's `/completion` requests. Every supported eval is generative pass@k, so all sample at `0.6` and their repeated
   * draws differ; the `when` is exhaustive so a new eval forces a decision.
   */
  val samplingTemperature: Double
    get() =
      when (this) {
        IFBENCH,
        IFSTRUCT,
        GPQA_DIAMOND,
        MATH_500 -> PASS_AT_K_TEMPERATURE
      }

  companion object {
    private const val PASS_AT_K_TEMPERATURE = 0.6

    /** The known eval `raw` names, or null: the crate's `from_eval_id`. */
    fun of(raw: String): KnownEvalId? = entries.firstOrNull { it.wire == raw }
  }
}

/**
 * An eval id parsed from the loose `parameter_eval_id`: the crate's `EvalId`. Total, as the crate's `From<String>` is: a known id is [Known], and
 * anything else is kept verbatim as [Unknown], so an eval the server lists before this client knows it still round-trips losslessly. A plain string
 * on the wire, not a tagged object.
 */
@Serializable(with = EvalId.Serializer::class)
sealed interface EvalId {
  /** The wire spelling: a known eval's canonical id, or the preserved string. */
  val wire: String

  /** As [KnownEvalId.samplingTemperature]; an unknown eval is greedy. */
  val samplingTemperature: Double

  data class Known(val id: KnownEvalId) : EvalId {
    override val wire: String
      get() = id.wire

    override val samplingTemperature: Double
      get() = id.samplingTemperature
  }

  data class Unknown(val raw: String) : EvalId {
    override val wire: String
      get() = raw

    override val samplingTemperature: Double
      get() = 0.0
  }

  companion object {
    fun of(raw: String): EvalId = KnownEvalId.of(raw)?.let(::Known) ?: Unknown(raw)
  }

  object Serializer : KSerializer<EvalId> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.EvalId", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): EvalId = of(decoder.decodeString())

    override fun serialize(encoder: Encoder, value: EvalId) = encoder.encodeString(value.wire)
  }
}
