@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.EncodeDefault
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// One eval sample's outcome: the `BenchmarkEvalCompletion` of pipette-mgmt's `crates/pipette-plan-types/src/submission/mod.rs`, with its
// stop reason. iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/Submission.swift`.

/**
 * Per-sample stop reason, as the snake_case tokens mgmt reads: the crate's `BenchmarkEvalCompletionStopReason`. [UNKNOWN] is the fallback whenever a
 * runtime cannot classify the stop, and what a row without one reads as.
 *
 * mgmt records a client's value as `recorded` however the client derived it, so an engine signal (llama.cpp's end of generation) and a heuristic look
 * alike here too.
 *
 * The crate's `doom_loop` is left out: it is what vLLM's runaway-repetition finish (`finish_reason = "repetition"`) produces. Android's engine wrote
 * it too, until #1386 removed its doom-loop detectors, but only into submissions: Android keeps no eval checkpoint, so no row this mirror reads holds
 * one, and a row that names it is refused rather than read as something it is not. iOS refuses it the same way.
 */
@Serializable
enum class BenchmarkEvalCompletionStopReason {
  /** The model emitted EOS before either bound: completion tokens under the cap, and prompt plus completion under any `parameter_max_context`. */
  @SerialName("eos") EOS,

  /** The sample hit the output-token cap, or the entry's `parameter_max_context` (which leaves completion tokens under the cap). */
  @SerialName("truncated") TRUNCATED,

  /** The sample produced no completion (empty output or a runtime crash); the detail is in `stop_detail`. */
  @SerialName("failure") FAILURE,

  /** Attempted but unclassifiable at generation: the MCQ arm, an unrecognized or absent stop signal, a resumed pre-feature checkpoint sample. */
  @SerialName("unknown") UNKNOWN,
}

/**
 * One eval sample's outcome, the crate's `BenchmarkEvalCompletion`, field for field. A crashed sample has [failed] set and an empty [completion],
 * which the server excludes from scoring; the local checkpoint keeps it so a later run skips the sample instead of crashing again.
 *
 * Flat, as the crate is, rather than iOS's completed-or-failed sum: a resumed checkpoint row reads back exactly as written, and a row the crate reads
 * (a `failed_reason` without `failed`, a failure with no `stop_detail`) reads the same here instead of being rewritten on the way through. Every
 * field but [id] and [completion] defaults on parse, so a pre-feature checkpoint loads.
 *
 * A failed sample is written with [stopReason] [BenchmarkEvalCompletionStopReason.FAILURE] and its reason in both [failedReason] and [stopDetail]:
 * `failed` and `failed_reason` are dual-written for legacy consumers until they are retired.
 *
 * A blank [id], which the crate's row holds and mgmt's upload (`SampleCompletion`) would refuse with a `400` after the run, cannot be built.
 */
@Serializable
data class BenchmarkEvalCompletion(
  /** Not blank, as the upload's `NonEmptyTrimmedString` reads it, and held untrimmed, so a checkpoint row reads back exactly as written. */
  val id: String,
  /** Required on every row, as the crate requires it; a failed one's is empty. */
  val completion: String,
  /** Written only when set, as the crate's `skip_serializing_if = "Not::not"` does, so a completed row carries no `failed` key. */
  @EncodeDefault(EncodeDefault.Mode.NEVER) val failed: @Serializable(StrictBoolean::class) Boolean = false,
  /** May start with `[<rfc3339-timestamp>] `; a reader must also accept a bare reason. */
  @SerialName("failed_reason") val failedReason: String? = null,
  /** Captured at generation and always written; a missing one reads as [BenchmarkEvalCompletionStopReason.UNKNOWN], and a `null` is refused. */
  @SerialName("stop_reason")
  val stopReason: @Serializable(StopReasonField::class) BenchmarkEvalCompletionStopReason = BenchmarkEvalCompletionStopReason.UNKNOWN,
  /** The raw signal behind [stopReason]: the crash detail for a failure, the runtime signal for an unknown. Null for a clean eos or truncation. */
  @SerialName("stop_detail") val stopDetail: String? = null,
  /**
   * Output tokens for this sample, which tell an eos (under the cap) from a truncation. The crate's `u64`, so [ULong] rather than [NonNegativeCount]:
   * a value the crate accepts past `Int32` reads back here rather than being refused. The upload reads it as an `i64`, but a checkpoint row is the
   * crate's and holds the whole `u64`, so the narrower bound is the upload writer's to apply, not this row's. Each runtime counts its own way, so
   * compare across runtimes only roughly.
   */
  @SerialName("completion_tokens") val completionTokens: @Serializable(StrictULong::class) ULong? = null,
) {
  init {
    if (rustTrim(id).isEmpty()) throw ModelError.EmptyValue()
  }
}

/** [BenchmarkEvalCompletionStopReason] as a field reads it, a `null` refused as serde refuses it. */
internal object StopReasonField :
  KSerializer<BenchmarkEvalCompletionStopReason> by NullRefusingEnum(
    BenchmarkEvalCompletionStopReason.serializer(),
    "BenchmarkEvalCompletionStopReason",
  )
