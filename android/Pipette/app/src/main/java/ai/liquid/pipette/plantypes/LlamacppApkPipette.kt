@file:OptIn(ExperimentalSerializationApi::class)

package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.MissingFieldException
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.descriptors.buildClassSerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonEncoder
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.jsonObject

// The llama.cpp runtime's Android half: pipette-mgmt's `crates/pipette-plan-types/src/runtime/llamacpp.rs`, the variant this app is,
// the flavor it builds, and the load mode its cells name. iOS has no Swift type for it (it refuses the variant as an Android runtime), so the shape
// is the crate's, styled as `ios/Pipette/Pipette/PlanTypes/Runtime/LlamacppIosPipette.swift` styles its counterpart.

/**
 * The Android pipette app's in-process llama.cpp, the crate's `LlamacppApkPipette`: always built from a git checkout, and with no local HTTP server,
 * so no `http_timeout_seconds` or raw `flags`. [source] is flattened into the runtime's own object on the wire, as the crate's `#[serde(flatten)]`
 * has it, so `type`, `repository_url`, `repository_version` and `flavor` sit side by side.
 */
@Serializable(with = LlamacppApkPipette.Serializer::class)
data class LlamacppApkPipette(val source: SourceRepository, val flavor: LlamacppApkPipetteFlavor) : Runtime {
  override val cliRef: String
    get() = "${source.repositoryVersion}:$flavor"

  /** The crate's `Display`, `{source}:{flavor}`: the canonical string logs and refusals name this runtime by, not an input spelling. */
  override fun toString(): String = "$source:$flavor"

  /**
   * The flattened object, `type` first, whether the value is written as a [Runtime] or on its own. kotlinx has no `flatten`, so the [source] fields
   * are read and written through [SourceRepository.Serializer] on the same object, aliases and their duplicate check included, and `flavor` beside
   * them. The descriptor is named for the crate's `type` tag, which the sealed [Runtime] reader dispatches on, and copies the source's fields rather
   * than restating them; a missing field is refused under that name, as every other type's is under its own, never a private class's.
   */
  object Serializer : KSerializer<LlamacppApkPipette> {
    private const val TYPE = "type"
    private const val FLAVOR = "flavor"

    private val flavorField = NullRefusingEnum(LlamacppApkPipetteFlavor.serializer(), "LlamacppApkPipetteFlavor")

    override val descriptor: SerialDescriptor =
      buildClassSerialDescriptor(RuntimeType.LLAMACPP_APK_PIPETTE.wire) {
        val source = SourceRepository.serializer().descriptor
        for (index in 0 until source.elementsCount) {
          element(source.getElementName(index), source.getElementDescriptor(index), source.getElementAnnotations(index))
        }
        element(FLAVOR, flavorField.descriptor)
      }

    private val tag = JsonPrimitive(descriptor.serialName)

    // The source's refusal is renamed for the flattened object it was read from, which is the type a plan names; its own name is the inner one.
    @Suppress("SwallowedException")
    override fun deserialize(decoder: Decoder): LlamacppApkPipette {
      val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
      val fields = input.decodeJsonElement() as? JsonObject ?: throw SerializationException("invalid type: expected a runtime object")
      val presentTag = fields[TYPE] ?: throw MissingFieldException(TYPE, descriptor.serialName)
      if (presentTag != tag) throw SerializationException("invalid value: `$TYPE` is not `${tag.content}`")
      val source =
        try {
          input.json.decodeFromJsonElement(SourceRepository.serializer(), fields)
        } catch (missing: MissingFieldException) {
          throw MissingFieldException(missing.missingFields, descriptor.serialName)
        }
      val flavor = fields[FLAVOR] ?: throw MissingFieldException(FLAVOR, descriptor.serialName)
      return LlamacppApkPipette(source, input.json.decodeFromJsonElement(flavorField, flavor))
    }

    override fun serialize(encoder: Encoder, value: LlamacppApkPipette) {
      val output = encoder as? JsonEncoder ?: throw SerializationException("plan types are written as JSON only")
      val source = output.json.encodeToJsonElement(SourceRepository.serializer(), value.source).jsonObject
      output.encodeJsonElement(JsonObject(mapOf(TYPE to tag) + source + (FLAVOR to output.json.encodeToJsonElement(flavorField, value.flavor))))
    }
  }
}

/**
 * Build target for the llama.cpp APK, the crate's `LlamacppApkPipetteFlavor`. One member, as in the crate: its own type so a second ABI is an added
 * case rather than a reinterpreted string.
 */
@Serializable
enum class LlamacppApkPipetteFlavor {
  @SerialName("android-arm64-v8") ANDROID_ARM64_V8;

  /** The spelling the wire carries, read off the serial names so there is no second list to drift. */
  val wire: String
    get() = serializer().descriptor.getElementName(ordinal)

  override fun toString(): String = wire
}

/**
 * How llama.cpp gets a model's weights into memory: the crate's `LlamacppLoadMode`, itself upstream's `llama_load_mode`, which supersedes the
 * deprecated `mmap` boolean. Declared here rather than reusing the app's `ai.liquid.pipette.LlamacppLoadMode`, which carries the C discriminant the
 * engine needs: this layer is the wire alone, and the mapping lives with the engine. The two spell the same five words, so the app's is the one
 * parallel list left; this one's [wire] is read off its serial names. All five modes, because the crate lets every apk cell name any of them; whether
 * this device can honor `direct_io` is for the engine to say at load, not for the parser.
 */
@Serializable
enum class LlamacppLoadMode {
  /** `LLAMA_LOAD_MODE_NONE`: read the weights into anonymous memory. Named `READ`, as plan-types names it, so it never reads as "unset". */
  @SerialName("none") READ,

  /** `LLAMA_LOAD_MODE_MMAP`: memory-map the file. llama.cpp's own default. */
  @SerialName("mmap") MMAP,

  /** `LLAMA_LOAD_MODE_MLOCK`: read in, then lock the pages against eviction. */
  @SerialName("mlock") MLOCK,

  /** `LLAMA_LOAD_MODE_MMAP_MLOCK`: map the file and lock the mapping. */
  @SerialName("mmap_mlock") MMAP_MLOCK,

  /** `LLAMA_LOAD_MODE_DIRECT_IO`: bypass the page cache where the platform supports it. */
  @SerialName("direct_io") DIRECT_IO;

  /** The spelling the wire carries, read off the serial names so there is no second list to drift. */
  val wire: String
    get() = serializer().descriptor.getElementName(ordinal)

  override fun toString(): String = wire
}
