@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import java.nio.ByteBuffer
import java.security.MessageDigest
import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.buildClassSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonClassDiscriminator
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

// The benchmark a plan names: pipette-mgmt's `crates/pipette-plan-types/src/benchmark/mod.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Benchmark/Benchmark.swift`, fields under their wire names. The params a submission declares are
// `BenchmarkParams.kt`, the sampling knobs `Sampling.kt`, the eval id `EvalId.kt`, and the corpus `Dataset.kt`.
//
// [BenchmarkId], [BenchmarkType] and [BenchmarkDefinition] share their names with the app's own types in `ai.liquid.pipette`, which the engine
// wiring (#1759) retires in favor of these; until then the two packages keep them apart.

/**
 * Opaque benchmark identifier as a plan writes it: the crate's `BenchmarkId`, checked as its `check_benchmark_id` checks it.
 *
 * An id, never an address: a catalog side (`local/…`, `remote/…`) is this client's way of finding a definition, and plans distribute ids alone, so a
 * `/` is refused rather than swallowed into the id. The grammar is the server's, `[A-Za-z0-9][A-Za-z0-9_.-]*`, which it mints and interpolates into
 * its keys. ASCII only: a Unicode letter or digit would pass [Char.isLetterOrDigit] and not the crate.
 */
@Serializable(with = BenchmarkId.Serializer::class)
@ConsistentCopyVisibility
data class BenchmarkId private constructor(override val value: String) : ValidatedString, Comparable<BenchmarkId> {
  override fun toString(): String = value

  override fun compareTo(other: BenchmarkId): Int = value.compareTo(other.value)

  companion object {
    fun of(value: String): BenchmarkId = if (validate(value)) BenchmarkId(value) else throw ModelError.InvalidBenchmarkId()

    fun validate(value: String): Boolean =
      value.isNotEmpty() && value[0].isAsciiAlphanumeric() && value.all { it.isAsciiAlphanumeric() || it == '_' || it == '.' || it == '-' }

    private fun Char.isAsciiAlphanumeric(): Boolean = this in 'A'..'Z' || this in 'a'..'z' || this in '0'..'9'
  }

  object Serializer : KSerializer<BenchmarkId> by validatedStringSerializer("BenchmarkId", ::of)
}

/**
 * The kind of measurement a benchmark performs: the crate's `BenchmarkType`, declared in its order, `snake_case` on the wire. A wire value outside
 * the set fails to decode.
 */
@Serializable
enum class BenchmarkType {
  @SerialName("prefill_throughput") PREFILL_THROUGHPUT,
  @SerialName("decode_throughput") DECODE_THROUGHPUT,
  @SerialName("end_to_end_latency") END_TO_END_LATENCY,
  @SerialName("max_memory_usage") MAX_MEMORY_USAGE,
  @SerialName("eval") EVAL,
  @SerialName("vlm_eval") VLM_EVAL,
  @SerialName("vl_throughput") VL_THROUGHPUT,
  @SerialName("vl_max_memory") VL_MAX_MEMORY,
  @SerialName("vl_spec_decode") VL_SPEC_DECODE;

  /** The `snake_case` spelling the wire carries, read off the serial names so there is no second list to drift. */
  val wire: String
    get() = serializer().descriptor.getElementName(ordinal)

  companion object {
    private val CATALOG_SIDES = listOf("local/", "remote/")

    /**
     * A type string in either spelling: the crate's `FromStr`. `kebab-case` is normalized to `snake_case` first, so `prefill-throughput` parses as
     * the `--type` filter advertises it.
     */
    fun parse(value: String): BenchmarkType {
      val wire = value.replace('-', '_')
      return entries.firstOrNull { it.wire == wire } ?: throw UnknownBenchmarkType(value)
    }

    /**
     * The type a benchmark id belongs to, by prefix: the crate's `from_id`. An optional `local/` or `remote/` catalog side is stripped first; an id
     * outside the known set is null, which a caller tolerates rather than rejects, so a client can list a benchmark of a kind it does not run. A
     * heuristic, not an authoritative type: prefer [BenchmarkDefinition.benchmarkType] wherever a definition is at hand. `vl_max_memory` is tested
     * before `vl_throughput`, in the crate's order.
     */
    @Suppress("CyclomaticComplexMethod")
    fun fromId(benchmarkId: String): BenchmarkType? {
      val id = CATALOG_SIDES.firstOrNull { benchmarkId.startsWith(it) }?.let { benchmarkId.removePrefix(it) } ?: benchmarkId
      return when {
        id.startsWith("prefill_throughput") -> PREFILL_THROUGHPUT
        id.startsWith("decode_throughput") -> DECODE_THROUGHPUT
        id.startsWith("end_to_end_latency") -> END_TO_END_LATENCY
        id.startsWith("max_memory_usage") -> MAX_MEMORY_USAGE
        id.startsWith("eval_") || id == "eval" -> EVAL
        id.startsWith("vlm_eval_") || id == "vlm_eval" -> VLM_EVAL
        id.startsWith("vl_max_memory") -> VL_MAX_MEMORY
        id.startsWith("vl_throughput") -> VL_THROUGHPUT
        id.startsWith("vl_spec_decode") -> VL_SPEC_DECODE
        else -> null
      }
    }
  }
}

/**
 * A type string, in either spelling, that names no [BenchmarkType]: the crate's `FromStr` error. Reached only from [BenchmarkType.parse], whose input
 * is a filter a person typed, not a plan, so unlike a plan's refusals it quotes the value, escaped and capped by [escapedQuoted].
 */
class UnknownBenchmarkType(value: String) : ModelError("unknown benchmark type ${escapedQuoted(value)}")

/**
 * Which half of the catalog a benchmark came from: the crate's `BenchmarkSource`. Not cosmetic: a definition the server sent is submittable, one this
 * device generated is not, so its result stays on the device.
 */
@Serializable
enum class BenchmarkSource {
  @SerialName("local") LOCAL,
  @SerialName("remote") REMOTE,
}

/**
 * Requests a cell keeps in flight at once: the crate's `BatchSize`, `1` when omitted. Zero is refused rather than run as `1`, which would file a
 * serial measurement under a batched id; past `Int32.max`, its warehouse column's, it is refused too. Decoded as a long first, so `2147483648` is
 * refused rather than truncated.
 */
@Serializable(with = BatchSize.Serializer::class)
@ConsistentCopyVisibility
data class BatchSize private constructor(val value: Int) : Comparable<BatchSize> {
  override fun compareTo(other: BatchSize): Int = value.compareTo(other.value)

  override fun toString(): String = value.toString()

  companion object {
    /** The reference procedure, one request in flight: the crate's `BatchSize::one` and its `Default`. */
    val ONE: BatchSize = BatchSize(1)

    fun of(value: Long): BatchSize =
      when {
        value < 1 -> throw ModelError.OutOfRange("parameter_batch_size must be at least 1, got $value")
        value > Int.MAX_VALUE -> throw ModelError.OutOfRange("parameter_batch_size must be at most ${Int.MAX_VALUE}, got $value")
        else -> BatchSize(value.toInt())
      }
  }

  object Serializer : KSerializer<BatchSize> by boundedIntegerSerializer("BatchSize", PrimitiveKind.INT, ::of, { it.value.toLong() })
}

/**
 * A benchmark definition: the crate's `BenchmarkDefinition`, internally tagged on `benchmark_type` with the kind's fields beside the tag in one flat
 * object, as serde writes it. An unknown type fails to decode. Each kind is its own class, as the crate's variants each hold a struct; a field the
 * crate marks `#[serde(default)]` carries its default here, and is written back, as the crate writes it.
 */
@Serializable
@JsonClassDiscriminator("benchmark_type")
sealed interface BenchmarkDefinition {
  val benchmarkId: BenchmarkId

  /** Authoritative, unlike [BenchmarkType.fromId], which guesses from an id. */
  val benchmarkType: BenchmarkType

  /** The corpus this benchmark downloads before it runs: the crate's `dataset()`, null for every kind but `vl_spec_decode`. */
  val dataset: Dataset?
    get() = null

  /** Null for the kinds that have no batch. */
  val batchSize: BatchSize?
    get() =
      when (this) {
        is PrefillThroughputBenchmark -> parameterBatchSize
        is DecodeThroughputBenchmark -> parameterBatchSize
        is EndToEndLatencyBenchmark -> parameterBatchSize
        is VlSpecDecodeBenchmark -> parameterBatchSize
        is MaxMemoryUsageBenchmark,
        is EvalBenchmark,
        is VlmEvalBenchmark,
        is VlThroughputBenchmark,
        is VlMaxMemoryBenchmark -> null
      }

  /** Greedy for every kind but eval and vlm_eval, whose temperature is its pin (or for text eval, its eval id's rule). */
  fun evalTemperature(): SamplingTemperature =
    when (this) {
      is EvalBenchmark -> samplingTemperature()
      is VlmEvalBenchmark -> samplingTemperature()
      else -> SamplingTemperature.GREEDY
    }
}

/** The timing kinds carry the batch as a parameter, so the id spells it (`_bs<n>`). */
@Serializable
@SerialName("prefill_throughput")
data class PrefillThroughputBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_prefill_tokens") val parameterPrefillTokens: NonNegativeCount,
  @SerialName("parameter_batch_size") val parameterBatchSize: BatchSize = BatchSize.ONE,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.PREFILL_THROUGHPUT
}

@Serializable
@SerialName("decode_throughput")
data class DecodeThroughputBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_prefill_tokens") val parameterPrefillTokens: NonNegativeCount,
  @SerialName("parameter_decode_tokens") val parameterDecodeTokens: PositiveCount,
  @SerialName("parameter_batch_size") val parameterBatchSize: BatchSize = BatchSize.ONE,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.DECODE_THROUGHPUT
}

@Serializable
@SerialName("end_to_end_latency")
data class EndToEndLatencyBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_prefill_tokens") val parameterPrefillTokens: NonNegativeCount,
  @SerialName("parameter_decode_tokens") val parameterDecodeTokens: PositiveCount,
  @SerialName("parameter_batch_size") val parameterBatchSize: BatchSize = BatchSize.ONE,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.END_TO_END_LATENCY
}

@Serializable
@SerialName("max_memory_usage")
data class MaxMemoryUsageBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_prefill_tokens") val parameterPrefillTokens: NonNegativeCount,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.MAX_MEMORY_USAGE
}

/**
 * An eval: the crate's `EvalBenchmark`. Every sampling knob is optional: an entry that omits one leaves the client's default in place, and one that
 * pins any is its own benchmark id. The optional fields are left out when unset, as the crate's `skip_serializing_if` leaves them.
 */
@Serializable
@SerialName("eval")
data class EvalBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_eval_id") val parameterEvalId: EvalId,
  @SerialName("parameter_dataset_name") val parameterDatasetName: String,
  @SerialName("parameter_max_tokens") val parameterMaxTokens: PositiveCount,
  /**
   * Where a sample's prompt plus output stops; echoed into results. A parameter, not a runtime flag, because it changes what is measured. Carried,
   * not honored: the crate's `check_cell_context` lets a bounded entry run only on vLLM and llama-server, refusing one on `llamacpp_apk_pipette` as
   * `RuntimeCannotBound`, so the engine here does not apply it.
   */
  @SerialName("parameter_max_context") val parameterMaxContext: PositiveCount? = null,
  @SerialName("parameter_mcq_choices") val parameterMcqChoices: List<String>? = null,
  @SerialName("parameter_temperature") val parameterTemperature: SamplingTemperature? = null,
  @SerialName("parameter_top_p") val parameterTopP: TopP? = null,
  @SerialName("parameter_top_k") val parameterTopK: TopK? = null,
  @SerialName("parameter_min_p") val parameterMinP: MinP? = null,
  @SerialName("parameter_seed") val parameterSeed: SamplingSeed? = null,
  /**
   * Typed where the crate carries `Vec<Value>` opaquely, as iOS types it: the engines here read each sample. See [EvalSample] for what it refuses.
   */
  val samples: List<EvalSample>? = null,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.EVAL

  /** The crate's `sampling_temperature`: the entry's pin, else the eval id's rule, which is in range for every known eval. */
  fun samplingTemperature(): SamplingTemperature = parameterTemperature ?: SamplingTemperature.of(parameterEvalId.samplingTemperature)

  /**
   * The seed to send with `sampleId`, or null when the entry pins none: the crate's `sample_seed`. Repeats (`<id>#k`) are independent draws only with
   * distinct seeds, so the repeat index offsets the base seed. A suffix that is no `u32` count (`#draft`, `#-5`, one past `u32::MAX`) leaves the base
   * seed alone. The sum wraps inside the cap, so the derived seed is one llama.cpp's 32-bit seed can carry.
   */
  fun sampleSeed(sampleId: String): Long? {
    val seed = parameterSeed?.value ?: return null
    return repeatSeed(seed, sampleId)
  }
}

private val U32_DIGITS = Regex("\\+?[0-9]+")

/** Rust's `str::parse::<u32>`: an optional `+`, then ASCII digits only, so a Unicode digit [String.toLongOrNull] would take is refused. */
private fun parseU32(value: String): Long? = if (U32_DIGITS.matches(value)) value.removePrefix("+").toLongOrNull()?.takeIf { it <= U32_MAX } else null

private fun repeatSeed(seed: Long, sampleId: String): Long {
  val repeat = if ('#' in sampleId) parseU32(sampleId.substringAfterLast('#')) ?: 0L else 0L
  return (seed + repeat) % (U32_MAX + 1)
}

/**
 * [SeedRule.PER_SAMPLE_SHA256]: the first four bytes of `sha256("<seed>|<sample_id>")` in UTF-8, big-endian, as an unsigned 32-bit integer: the
 * crate's `per_sample_seed`.
 */
private fun perSampleSeed(seed: Long, sampleId: String): Long {
  val digest = MessageDigest.getInstance("SHA-256").digest("$seed|$sampleId".toByteArray(Charsets.UTF_8))
  return ByteBuffer.wrap(digest, 0, Int.SIZE_BYTES).int.toUInt().toLong()
}

/**
 * One eval row: an id and its chat messages, the two fields the engines here read. Narrower than the crate's opaque `Value` row, as iOS's
 * `EvalSample` is: a row that is not an object with a string `id` and a `messages` list of string-to-string maps (a numeric id, a multimodal content
 * array) fails the whole definition's decode, where the crate reads it. Any other key in a row is ignored.
 */
@Serializable data class EvalSample(val id: String, val messages: List<Map<String, String>>)

/**
 * A vision-language accuracy eval: the crate's `VlmEvalBenchmark`. Every sampling knob is optional: an entry that pins none decodes greedily with
 * every other sampler neutral. A catalog entry pins its samples as a `vlm-eval-corpus/1` [dataset]; a local definition carries them inline in
 * [samples].
 */
@Serializable
@SerialName("vlm_eval")
data class VlmEvalBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_lmms_task") val parameterLmmsTask: String,
  @SerialName("parameter_dataset_version") val parameterDatasetVersion: String,
  @SerialName("parameter_sample_count") val parameterSampleCount: PositiveCount,
  @SerialName("parameter_max_tokens") val parameterMaxTokens: PositiveCount,
  @SerialName("parameter_mcq_choices") val parameterMcqChoices: List<String>? = null,
  @SerialName("parameter_temperature") val parameterTemperature: SamplingTemperature? = null,
  @SerialName("parameter_top_p") val parameterTopP: TopP? = null,
  @SerialName("parameter_top_k") val parameterTopK: TopK? = null,
  @SerialName("parameter_min_p") val parameterMinP: MinP? = null,
  @SerialName("parameter_presence_penalty") val parameterPresencePenalty: PresencePenalty? = null,
  @SerialName("parameter_repeat_penalty") val parameterRepeatPenalty: RepeatPenalty? = null,
  @SerialName("parameter_seed") val parameterSeed: SamplingSeed? = null,
  @SerialName("parameter_seed_rule") val parameterSeedRule: SeedRule? = null,
  @SerialName("parameter_prompt_profile") val parameterPromptProfile: String? = null,
  @SerialName("parameter_image_tokens") val parameterImageTokens: PositiveCount? = null,
  override val dataset: Dataset? = null,
  val recipe: JsonObject? = null,
  val samples: List<VlmEvalSample>? = null,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.VLM_EVAL

  /** The entry's temperature, else greedy: the crate's `VlmEvalBenchmark::sampling_temperature`. */
  fun samplingTemperature(): SamplingTemperature = parameterTemperature ?: SamplingTemperature.GREEDY

  /** The seed to send with `sampleId`, or null when the entry pins none, by the entry's [SeedRule]: the crate's `VlmEvalBenchmark::sample_seed`. */
  fun sampleSeed(sampleId: String): Long? {
    val seed = parameterSeed?.value ?: return null
    return when (parameterSeedRule) {
      null -> repeatSeed(seed, sampleId)
      SeedRule.PER_SAMPLE_SHA256 -> perSampleSeed(seed, sampleId)
    }
  }
}

/**
 * One prompt of a `vlm_eval`: the crate's `chat::EvalSample`, named `VlmEvalSample` here to keep [EvalBenchmark]'s text-only [EvalSample] distinct.
 */
@Serializable
data class VlmEvalSample(
  val id: String,
  val messages: List<ChatMessage>,
  @SerialName("chat_template_kwargs") val chatTemplateKwargs: JsonObject? = null,
)

/** One chat turn in a [VlmEvalSample]: the crate's `ChatMessage`. */
@Serializable data class ChatMessage(val role: ChatRole, val content: MessageContent)

/** The speaker of a [ChatMessage]: the crate's `ChatRole`. */
@Serializable
enum class ChatRole {
  @SerialName("system") SYSTEM,
  @SerialName("user") USER,
  @SerialName("assistant") ASSISTANT,
}

/** The content of a [ChatMessage], a plain string or an array of multimodal parts: the crate's untagged `MessageContent`. */
@Serializable(with = MessageContent.Serializer::class)
sealed interface MessageContent {
  data class Text(val value: String) : MessageContent

  data class Parts(val parts: List<ContentPart>) : MessageContent

  object Serializer : KSerializer<MessageContent> {
    override val descriptor: SerialDescriptor = buildClassSerialDescriptor("ai.liquid.pipette.plantypes.MessageContent")

    override fun deserialize(decoder: Decoder): MessageContent {
      val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
      return when (val element = input.decodeJsonElement()) {
        is JsonPrimitive ->
          if (element.isString) Text(element.content)
          else throw SerializationException("invalid type: message content must be a string or an array of parts")
        is JsonArray -> Parts(input.json.decodeFromJsonElement(ListSerializer(ContentPart.serializer()), element))
        else -> throw SerializationException("invalid type: message content must be a string or an array of parts")
      }
    }

    override fun serialize(encoder: Encoder, value: MessageContent) {
      val output = jsonEncoder(encoder)
      when (value) {
        is Text -> output.encodeString(value.value)
        is Parts -> output.encodeSerializableValue(ListSerializer(ContentPart.serializer()), value.parts)
      }
    }
  }
}

/** One part of a multimodal [MessageContent.Parts] message: the crate's `ContentPart`, tagged on `type` (the default discriminator of [PlanJson]). */
@Serializable
sealed interface ContentPart {
  @Serializable @SerialName("text") data class Text(val text: String) : ContentPart

  @Serializable @SerialName("image_url") data class ImageUrlPart(@SerialName("image_url") val imageUrl: ImageUrl) : ContentPart
}

/** An image part's `data:` URI: the crate's `ImageUrl`. */
@Serializable data class ImageUrl(val url: String)

/** The crate's `default_num_images`: an entry that omits the count holds one image. */
val DEFAULT_NUM_IMAGES: NonNegativeCount = NonNegativeCount.validated(1)

@Serializable
@SerialName("vl_throughput")
data class VlThroughputBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_image_width") val parameterImageWidth: PositiveCount,
  @SerialName("parameter_image_height") val parameterImageHeight: PositiveCount,
  @SerialName("parameter_text_tokens") val parameterTextTokens: NonNegativeCount,
  @SerialName("parameter_decode_tokens") val parameterDecodeTokens: PositiveCount,
  /** More than one is multi-frame or video. */
  @SerialName("parameter_num_images") val parameterNumImages: NonNegativeCount = DEFAULT_NUM_IMAGES,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.VL_THROUGHPUT
}

@Serializable
@SerialName("vl_max_memory")
data class VlMaxMemoryBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  @SerialName("parameter_image_width") val parameterImageWidth: PositiveCount,
  @SerialName("parameter_image_height") val parameterImageHeight: PositiveCount,
  @SerialName("parameter_text_tokens") val parameterTextTokens: NonNegativeCount = NonNegativeCount.ZERO,
  @SerialName("parameter_decode_tokens") val parameterDecodeTokens: PositiveCount? = null,
  @SerialName("parameter_num_images") val parameterNumImages: NonNegativeCount = DEFAULT_NUM_IMAGES,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.VL_MAX_MEMORY
}

/**
 * A VL model over a real image and text corpus, its drafter on or off as the run's `speculative_enabled` says: the crate's `VlSpecDecodeBenchmark`.
 * Both arms share the id and the server joins their rows; the draft length is a parameter because it changes the measurement on a fixed model.
 */
@Serializable
@SerialName("vl_spec_decode")
data class VlSpecDecodeBenchmark(
  @SerialName("benchmark_id") override val benchmarkId: BenchmarkId,
  /** Tokens the drafter proposes per verification step. */
  @SerialName("parameter_draft_length") val parameterDraftLength: PositiveCount,
  /** Generation cap per turn. */
  @SerialName("parameter_max_tokens") val parameterMaxTokens: PositiveCount,
  @SerialName("parameter_batch_size") val parameterBatchSize: BatchSize = BatchSize.ONE,
  /** Greedy unless the entry pins one, since sampling moves the acceptance rate. Absent, not null: the crate's field is a plain temperature. */
  @SerialName("parameter_temperature") val parameterTemperature: SamplingTemperature = SamplingTemperature.GREEDY,
  override val dataset: Dataset,
) : BenchmarkDefinition {
  override val benchmarkType: BenchmarkType
    get() = BenchmarkType.VL_SPEC_DECODE
}
