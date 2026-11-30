package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.SerialKind
import kotlinx.serialization.descriptors.buildClassSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonEncoder
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

// The Model family: pipette-mgmt's `crates/pipette-plan-types/src/model/mod.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Model/Model.swift`: `Model` over the per-format coordinates, and the wire machinery its flattened sources share.
// The GGUF formats are `Gguf.kt`. Identity only, as the crate keeps it.

/**
 * A model deployment coordinate, tagged by artifact format: the Android subset of the crate's `Model`, the two formats the llama.cpp engine loads.
 * This is the model spec (identity): no flags and no resolved paths, as in the crate.
 *
 * Every other `type` the crate has fails to decode as an unknown model type: there is no MLX, ONNX Runtime GenAI, OpenVINO or torch engine on
 * Android, Apple Foundation runs on Apple platforms only, and the llama.cpp engine has no drafter for `gguf_vision_speculative`. To accept one would
 * strand a run at load time instead of refusing it at parse time.
 *
 * [Serializer] matches the crate's serde shape: a `type` discriminator, a `source` sub-tag, and the source's fields, the HF coordinate among them,
 * flattened beside both, so a manifest is readable by the same tooling. The mirror is stricter than serde in two buffered-content corners mgmt never
 * writes, and refuses both: a `source` tag given as an integer variant index, and a unit enum written as a one-key map.
 */
@Serializable(with = Model.Serializer::class)
sealed interface Model {
  /** The access token this model carries for fetching, if any: the crate's `Model::auth_token`. Only a gated HF source can carry one. */
  val authToken: AuthToken?
    get() =
      when (this) {
        is GgufText -> source.authToken
        is GgufVision -> source.authToken
      }

  /** A copy with every source's auth token cleared: the crate's `Model::without_auth_token`, and the form persisted anywhere on disk. */
  val withoutAuthToken: Model
    get() =
      when (this) {
        is GgufText -> GgufText(source.withoutAuthToken)
        is GgufVision -> GgufVision(source.withoutAuthToken)
      }

  /**
   * A copy with a vault source's `custom_label` cleared, the form a digest is taken over. The server drops the key from every object whose `source`
   * or `type` starts with `vault_`; a model is one such object and nests none, so this is the same rule.
   */
  val withoutCustomLabel: Model
    get() =
      when (this) {
        is GgufText -> GgufText(source.withoutCustomLabel)
        is GgufVision -> GgufVision(source.withoutCustomLabel)
      }

  /**
   * The crate's `Model` serde: internally tagged by `type`, the source flattened beside it and tagged by `source`. Hand-written, because neither tag
   * nests: both sit in one object with the fields of the arm they pick, which no generated serializer spells.
   *
   * A JSON-only serializer, as every plan-types value is read through [PlanJson]. A refusal surfaces as a [SerializationException], carrying the
   * [ModelError] where a value's rule refused it.
   */
  object Serializer : KSerializer<Model> {
    private const val TYPE = "type"

    /** One `type` arm: the `source` tags it has an arm for, and its reader, which returns null for any other tag. */
    private class Arm(val sourceTags: Set<String>, val read: (WireFields) -> Model?)

    /** The arm of each `type` this mirror reads: the one dispatch table, so [TYPES] is what [deserialize] accepts. */
    private val ARMS: Map<String, Arm> =
      mapOf(
        ModelType.GGUF_TEXT.wire to Arm(GgufTextSource.TAGS) { fields -> GgufTextSource.read(fields)?.let(::GgufText) },
        ModelType.GGUF_VISION.wire to Arm(GgufVisionSource.TAGS) { fields -> GgufVisionSource.read(fields)?.let(::GgufVision) },
      )

    /** Every `type` [deserialize] accepts, for the contract test's variant check. */
    internal val TYPES: Set<String>
      get() = ARMS.keys

    /**
     * The tags the crate's models and sources spell, whether or not this mirror reads them: the only values a refusal names. Anything else may be a
     * pasted secret (a lowercase token or an id fits any tag-shaped pattern), so it is named by nothing, as the runtime's refusal does.
     */
    private val CRATE_WORDS: Set<String> =
      ModelType.entries.map { it.wire }.toSet() +
        setOf(
          SourceTag.HUGGINGFACE,
          SourceTag.RELATIVE_FILE,
          SourceTag.ABSOLUTE_FILE,
          SourceTag.RELATIVE_FILES,
          SourceTag.ABSOLUTE_FILES,
          SourceTag.URL,
          SourceTag.VAULT_URL,
          "vault_archive",
          "relative_dir",
          "absolute_dir",
        )

    /**
     * serde's refusal of an internally tagged enum's unknown tag: "unknown variant", the value, then "expected one of" and the tags this mirror
     * reads. The value is named only when it is a word the crate knows.
     */
    private fun unknownVariant(value: String, known: Set<String>): SerializationException {
      val named = if (value in CRATE_WORDS) " `$value`" else ""
      return SerializationException("unknown variant$named, expected one of ${known.joinToString { "`$it`" }}")
    }

    override val descriptor: SerialDescriptor =
      buildClassSerialDescriptor("ai.liquid.pipette.plantypes.Model") { element(TYPE, String.serializer().descriptor) }

    override fun deserialize(decoder: Decoder): Model {
      val input = decoder as? JsonDecoder ?: throw SerializationException("a model is read from JSON only")
      val fields = WireFields(input.decodeJsonElement() as? JsonObject ?: throw SerializationException("a model is a JSON object"))
      return decodeChecked {
        val type = fields.tag(TYPE)
        val arm = ARMS[type] ?: throw unknownVariant(type, TYPES)
        arm.read(fields) ?: throw unknownVariant(fields.tag(SourceTag.KEY), arm.sourceTags)
      }
    }

    override fun serialize(encoder: Encoder, value: Model) {
      val output = encoder as? JsonEncoder ?: throw SerializationException("a model is written as JSON only")
      val out = WireWriter()
      when (value) {
        is GgufText -> value.source.write(out.put(TYPE, ModelType.GGUF_TEXT.wire))
        is GgufVision -> value.source.write(out.put(TYPE, ModelType.GGUF_VISION.wire))
      }
      output.encodeJsonElement(out.build())
    }
  }
}

/**
 * plan-types `ModelType`, the discriminant 1:1 with the crate's `Model` variants. Every variant, not just the two this app loads, so a flag axis
 * keyed on a desktop or iOS model still reads, and a spelling the crate does not know fails to decode here exactly as it does there, as [RuntimeType]
 * is.
 */
@Serializable
enum class ModelType(val wire: String) {
  @SerialName("gguf_text") GGUF_TEXT("gguf_text"),
  @SerialName("gguf_vision") GGUF_VISION("gguf_vision"),
  @SerialName("gguf_vision_speculative") GGUF_VISION_SPECULATIVE("gguf_vision_speculative"),
  @SerialName("mlx") MLX("mlx"),
  @SerialName("mlx_speculative") MLX_SPECULATIVE("mlx_speculative"),
  @SerialName("torch") TORCH("torch"),
  @SerialName("torch_speculative") TORCH_SPECULATIVE("torch_speculative"),
  @SerialName("openvino") OPENVINO("openvino"),
  @SerialName("onnx_genai") ONNX_GENAI("onnx_genai"),
  @SerialName("apple_foundation_text") APPLE_FOUNDATION_TEXT("apple_foundation_text"),
  @SerialName("core_ai") CORE_AI("core_ai");

  override fun toString(): String = wire

  companion object {
    /** The kind of a concrete [Model], the crate's `ModelType::of`. Exhaustive, so a new [Model] subtype fails to compile until classified. */
    fun of(model: Model): ModelType =
      when (model) {
        is GgufText -> GGUF_TEXT
        is GgufVision -> GGUF_VISION
      }
  }
}

/**
 * A vault source's `custom_label`, the vault record's name: the crate's `Option<NonEmptyTrimmedString>` on each vault arm.
 *
 * Display text that names nothing, so any two compare equal and hash alike, as [HfRepo.authToken] is left out of a repo's identity. The nullable sits
 * inside: a nullable `CustomLabel` would tell an absent label from a present one.
 */
class CustomLabel(val value: NonEmptyTrimmedString?) {
  override fun equals(other: Any?): Boolean = other is CustomLabel

  override fun hashCode(): Int = 0

  override fun toString(): String = value?.value ?: "<no label>"

  companion object {
    /** No label, what an absent or `null` `custom_label` reads as. */
    val NONE: CustomLabel = CustomLabel(null)
  }
}

/** The nested `source` tag's key and values, every arm a GGUF model has, in the crate's spelling. */
internal object SourceTag {
  const val KEY = "source"
  const val HUGGINGFACE = "huggingface"
  const val RELATIVE_FILE = "relative_file"
  const val ABSOLUTE_FILE = "absolute_file"
  const val RELATIVE_FILES = "relative_files"
  const val ABSOLUTE_FILES = "absolute_files"
  const val URL = "url"
  const val VAULT_URL = "vault_url"
}

/**
 * The fields of one flattened model object, read as serde reads a struct: a key the arm does not name is ignored, an absent or `null` optional is
 * absent, an absent required field is refused with serde's wording, and so is a required field given as `null`. Each value decodes through its own
 * type's serializer, so its rule runs.
 */
internal class WireFields(private val fields: JsonObject) {
  /**
   * The field's value, refused by name when it is the wrong kind. kotlinx's tree decoder reads an object or array where a string belongs with an
   * [IndexOutOfBoundsException], not a [SerializationException], and a bare number with a message naming its own path and options, so the kind is
   * checked before the value is decoded.
   */
  @Suppress("SwallowedException") // the cause quotes the input, so it is dropped on purpose; see decodePlan
  fun <T : Any> optional(key: String, serializer: KSerializer<T>): T? {
    val element = fields[key]?.takeUnless { it is JsonNull } ?: return null
    val kind = serializer.descriptor.kind
    if (kind is PrimitiveKind) {
      val got =
        when {
          element !is JsonPrimitive -> if (element is JsonObject) "map" else "sequence"
          kind == PrimitiveKind.STRING && !element.isString -> if (element.content == "true" || element.content == "false") "boolean" else "number"
          else -> null
        }
      if (got != null) throw SerializationException("field `$key`: invalid type: $got, expected ${kindWord(kind)}")
    }
    return try {
      PlanJson.decodeFromJsonElement(serializer, element)
    } catch (error: SerializationException) {
      // A validator's refusal names its type and rule and no value; it is kept whole and stays the mirror's own refusal. Any other cause may quote
      // the input, so only the sanitized message is kept.
      val validator = error.cause as? ModelError
      throw if (validator != null) {
        SerializationException("field `$key`: ${validator.message}", validator)
      } else {
        SerializationException("field `$key`: ${error.messageWithoutInput()}")
      }
    }
  }

  fun <T : Any> required(key: String, serializer: KSerializer<T>): T =
    optional(key, serializer)
      ?: throw SerializationException(
        if (fields[key] is JsonNull) "field `$key`: invalid type: null, expected ${kindWord(serializer.descriptor.kind)}" else "missing field `$key`"
      )

  /** A wire kind as serde's `expected` names it. */
  private fun kindWord(kind: SerialKind): String =
    when (kind) {
      PrimitiveKind.STRING -> "a string"
      PrimitiveKind.BOOLEAN -> "a boolean"
      PrimitiveKind.CHAR -> "a character"
      is PrimitiveKind -> "a number"
      else -> "a value"
    }

  /** A tag, `type` or `source`: a bare string, required. */
  fun tag(key: String): String = required(key, String.serializer())

  /** The flattened `HfRepo`. Decode accepts an `auth_token`: that is how a claim delivers the credential. */
  fun hfRepo(): HfRepo =
    HfRepo(
      org = required("org", HfOrg.Serializer),
      repoName = required("repo_name", HfRepoName.Serializer),
      revision = optional("revision", HfRevision.Serializer),
      authToken = optional("auth_token", AuthToken.Serializer),
    )

  fun principalId(): VaultPrincipalId = required("principal_id", VaultPrincipalId.Serializer)

  /** Absent or `null` is no label, as the crate's `Option` reads both. */
  fun customLabel(): CustomLabel = CustomLabel(optional("custom_label", NonEmptyTrimmedString.Serializer))
}

/**
 * One flattened model object being written, as serde writes it: an absent optional is left out, as `skip_serializing_if = "Option::is_none"` has it.
 */
internal class WireWriter {
  private val fields = LinkedHashMap<String, JsonElement>()

  fun put(key: String, value: String): WireWriter = apply { fields[key] = JsonPrimitive(value) }

  fun put(key: String, value: ValidatedString?): WireWriter = apply { if (value != null) fields[key] = JsonPrimitive(value.value) }

  /** The `source` tag of a non-HF arm. */
  fun tagged(source: String): WireWriter = put(SourceTag.KEY, source)

  /**
   * The `huggingface` tag and the flattened coordinate. The credential is never written down, a deliberate divergence from the crate's `HfRepo`
   * serialization that iOS shares: a model is written to disk and into submissions, and the token must reach neither.
   */
  fun hfRepo(repo: HfRepo): WireWriter =
    tagged(SourceTag.HUGGINGFACE).put("org", repo.org).put("repo_name", repo.repoName).put("revision", repo.revision)

  /** The fields every vault arm ends with. */
  fun vault(principalId: VaultPrincipalId, customLabel: CustomLabel): WireWriter =
    put("principal_id", principalId).put("custom_label", customLabel.value)

  fun build(): JsonObject = JsonObject(fields)
}
