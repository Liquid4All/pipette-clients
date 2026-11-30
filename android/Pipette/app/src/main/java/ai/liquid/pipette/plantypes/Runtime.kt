package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.InternalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.KeepGeneratedSerializer
import kotlinx.serialization.SealedClassSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNames
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.JsonTransformingSerializer

// The runtime a cell names: pipette-mgmt's `crates/pipette-plan-types/src/runtime/mod.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Runtime/Runtime.swift`: its build identity ([Runtime] and the repository coordinates it carries), plus
// [RuntimeType], the discriminant the flag axes and the claim path key on. Each engine's flavor is its module's file beside this one, as
// `LlamacppApkPipette.kt` is llama.cpp's.

/**
 * plan-types `Runtime`, narrowed to the one an Android phone can be. Identity only: which engine build this is, never how a cell configures it; the
 * crate's `RunRequest` carries `runtime` and `runtime_flags` apart, and so does this mirror.
 *
 * On the wire it is the crate's internally tagged enum, `type` naming the variant beside its fields. A desktop or iOS runtime is not modelled as an
 * `unsupported` case: it fails to decode, because a runtime this device cannot be is not a [Runtime], and the claim path turns that refusal into a
 * named terminal one. A runtime Android gains later is one more subtype here and one more arm in [RuntimeType.of].
 *
 * Each case writes its own tag, so a [LlamacppApkPipette] encoded directly is the same object as one encoded as a [Runtime]. Read through the sealed
 * reader the plugin would generate, after a tag naming a runtime the crate knows and this device cannot be is refused by name.
 */
@Serializable(with = Runtime.Serializer::class)
sealed interface Runtime {
  /** The compact ref a listing shows, the crate's `Runtime::cli_ref`: `<version>:<flavor>` for llama.cpp, without the repository. */
  val cliRef: String

  /** The sealed reader, behind a refusal that names a desktop or iOS runtime as one, and a writer that leaves the tag to each case. */
  object Serializer : KSerializer<Runtime> {
    /** The plugin's own sealed serializer, built by hand because the type's serializer is this one; `type` is [PlanJson]'s default tag. */
    @OptIn(InternalSerializationApi::class)
    private val reader: KSerializer<Runtime> =
      SealedClassSerializer(
        "ai.liquid.pipette.plantypes.Runtime",
        Runtime::class,
        arrayOf(LlamacppApkPipette::class),
        arrayOf(LlamacppApkPipette.Serializer),
      )

    override val descriptor: SerialDescriptor = reader.descriptor

    override fun deserialize(decoder: Decoder): Runtime {
      val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
      val element = input.decodeJsonElement()
      val tag = ((element as? JsonObject)?.get("type") as? JsonPrimitive)?.takeIf { it.isString }?.content
      val elsewhere = RuntimeType.entries.firstOrNull { it.wire == tag && it.wire !in descriptor.getElementDescriptor(1).elementNamesSet() }
      if (elsewhere != null) throw SerializationException("`type` is `${elsewhere.wire}`, a runtime the crate knows and this device cannot be")
      return input.json.decodeFromJsonElement(reader, element)
    }

    override fun serialize(encoder: Encoder, value: Runtime) =
      when (value) {
        is LlamacppApkPipette -> encoder.encodeSerializableValue(LlamacppApkPipette.Serializer, value)
      }
  }
}

private fun SerialDescriptor.elementNamesSet(): Set<String> = (0 until elementsCount).map(::getElementName).toSet()

/**
 * The normalization behind [RepositoryUrl], the crate's `strip_url_scheme`: every pasted form (HTTPS, SSH, scp-like, a `.git` suffix) reduces to
 * `<host>/<org>/<repo>`. Infallible, as the crate's sanitizer is: a coordinate is reduced, never refused.
 */
private fun stripUrlScheme(raw: String): String {
  var s = rustTrim(raw)
  SCHEMES.firstOrNull { s.startsWith(it) }?.let { s = s.removePrefix(it) }
  // Userinfo (`git@…`, `user:token@…`): a `@` before the first path `/`.
  val at = s.indexOf('@')
  if (at >= 0 && '/' !in s.substring(0, at)) s = s.substring(at + 1)
  // The scp-like `host:org/repo` separator: the first `:` when no `/` precedes it.
  val colon = s.indexOf(':')
  if (colon >= 0 && '/' !in s.substring(0, colon)) s = s.substring(0, colon) + "/" + s.substring(colon + 1)
  val trimmed = s.trimEnd('/')
  return trimmed.removeSuffix(".git").trimEnd('/')
}

private val SCHEMES = listOf("https://", "http://", "ssh://", "git://")

/**
 * A source repository as `<host>/<org>/<repo>` (`github.com/ggml-org/llama.cpp`): the crate's `RepositoryUrl`. Normalized at construction, so
 * `https://github.com/x/y.git` and `github.com/x/y` are one repository here as they are upstream.
 */
@Serializable(with = RepositoryUrl.Serializer::class)
@ConsistentCopyVisibility
data class RepositoryUrl private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  /** The `<org>/<repo>` portion, dropping the leading host: the crate's `org_repo`. */
  val orgRepo: String
    get() = value.substringAfter('/', value)

  companion object {
    fun of(raw: String): RepositoryUrl = RepositoryUrl(stripUrlScheme(raw))
  }

  object Serializer : KSerializer<RepositoryUrl> by validatedStringSerializer("RepositoryUrl", ::of)
}

/**
 * A source checkout, the repo URL plus the ref built from it: the crate's `SourceRepository`. The two travel together because a `repository_version`
 * (a release tag like `b5000`, or a commit) means nothing without its `repository_url`. Each field also reads under the crate's `#[serde(alias)]`
 * spelling and is written only under its canonical one.
 */
@OptIn(ExperimentalSerializationApi::class)
@KeepGeneratedSerializer
@Serializable(with = SourceRepository.Serializer::class)
data class SourceRepository(
  @SerialName("repository_url") @JsonNames("source_repo") val repositoryUrl: RepositoryUrl,
  /** A [NonEmptyString], so an empty pin is refused on the way in: a descriptor asserting a build it cannot name is worse than a refused claim. */
  @SerialName("repository_version") @JsonNames("version") val repositoryVersion: NonEmptyString,
) {
  /** `<repository_url>@<repository_version>`, the crate's `Display`: the repo stays in, so a fork or another host is not mistaken for upstream. */
  override fun toString(): String = "$repositoryUrl@$repositoryVersion"

  /**
   * The reader and writer every [SourceRepository] goes through, a [LlamacppApkPipette]'s flattened one included. Its own standalone serializer
   * besides, though no plan holds a bare one: it is what a standalone decode of the type would reach, so that read refuses a field spelled both ways
   * too rather than being the one path that does not.
   */
  object Serializer : KSerializer<SourceRepository> by RefuseAliasedTwice(generatedSerializer())
}

/**
 * `serializer` with a key and its alias refused together, as serde refuses the pair as a duplicate field; kotlinx would read one and drop the other
 * unread, so which value a run used would depend on the spelling. The aliases are each field's `@JsonNames`, read off the descriptor, so they are
 * declared once. Here rather than beside [DenyUnknownFields] in `FlagDecoding.kt` because a runtime source is its only user.
 */
@OptIn(ExperimentalSerializationApi::class)
internal class RefuseAliasedTwice<T : Any>(serializer: KSerializer<T>) : JsonTransformingSerializer<T>(serializer) {
  /** Each field's canonical key, and the alias spellings it also reads under. */
  internal val aliases: Map<String, List<String>> =
    (0 until descriptor.elementsCount)
      .associate { index ->
        descriptor.getElementName(index) to descriptor.getElementAnnotations(index).filterIsInstance<JsonNames>().flatMap { it.names.toList() }
      }
      .filterValues { it.isNotEmpty() }

  override fun transformDeserialize(element: JsonElement): JsonElement {
    val fields = element as? JsonObject ?: return element
    aliases.entries
      .firstOrNull { (key, spellings) -> (spellings + key).count { it in fields } > 1 }
      ?.let { throw SerializationException("duplicate field `${it.key}`") }
    return fields
  }
}

/**
 * `serializer` for a case of an internally tagged type, with the case's tag written first under `key`, as serde writes it: the serial name the sealed
 * reader dispatches on. On the way in the tag must be this case's, and is dropped before the fields are read: the case has no untagged form.
 */
internal class TagWriting<T : Any>(private val key: String, serializer: KSerializer<T>) : JsonTransformingSerializer<T>(serializer) {
  private val tag = JsonPrimitive(descriptor.serialName)

  override fun transformSerialize(element: JsonElement): JsonElement {
    val fields = element as? JsonObject ?: return element
    return JsonObject(mapOf(key to tag) + (fields - key))
  }

  override fun transformDeserialize(element: JsonElement): JsonElement {
    val fields = element as? JsonObject ?: return element
    val given = fields[key] ?: throw SerializationException("missing field `$key`")
    if (given != tag) throw SerializationException("invalid value: `$key` is not `${tag.content}`")
    return JsonObject(fields - key)
  }
}

/**
 * `serializer` for an enum field, with `null` refused as serde refuses it, "invalid type: null", rather than worded as an unknown variant.
 * [crateName] is the crate's type, as serde's message names it.
 */
internal class NullRefusingEnum<T : Enum<T>>(private val serializer: KSerializer<T>, private val crateName: String) : KSerializer<T> {
  override val descriptor: SerialDescriptor = serializer.descriptor

  override fun deserialize(decoder: Decoder): T {
    val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
    val element = input.decodeJsonElement()
    if (element is JsonNull) throw SerializationException("invalid type: null, expected enum $crateName")
    return input.json.decodeFromJsonElement(serializer, element)
  }

  override fun serialize(encoder: Encoder, value: T) = serializer.serialize(encoder, value)
}

/**
 * plan-types `RuntimeType`, the discriminant 1:1 with the crate's `Runtime` variants. Every variant, not just the Android one, so a spelling the
 * crate does not know fails to decode here exactly as it does there, and a flag axis keyed on a desktop runtime still reads.
 */
@Serializable
enum class RuntimeType(val wire: String) {
  @SerialName("llamacpp_cli_stock_tools") LLAMACPP_CLI_STOCK_TOOLS("llamacpp_cli_stock_tools"),
  @SerialName("llamacpp_apk_pipette") LLAMACPP_APK_PIPETTE("llamacpp_apk_pipette"),
  @SerialName("llamacpp_ios_pipette") LLAMACPP_IOS_PIPETTE("llamacpp_ios_pipette"),
  @SerialName("mlx_macos_pipette") MLX_MACOS_PIPETTE("mlx_macos_pipette"),
  @SerialName("mlx_ios_pipette") MLX_IOS_PIPETTE("mlx_ios_pipette"),
  @SerialName("docker_vllm") DOCKER_VLLM("docker_vllm"),
  @SerialName("docker_sglang") DOCKER_SGLANG("docker_sglang"),
  @SerialName("uv_vllm") UV_VLLM("uv_vllm"),
  @SerialName("uv_sglang") UV_SGLANG("uv_sglang"),
  @SerialName("uv_openvino") UV_OPENVINO("uv_openvino"),
  @SerialName("uv_onnx_genai") UV_ONNX_GENAI("uv_onnx_genai"),
  @SerialName("ovms") OVMS("ovms"),
  @SerialName("onnx_genai_ios_pipette") ONNX_GENAI_IOS_PIPETTE("onnx_genai_ios_pipette"),
  @SerialName("apple_foundation") APPLE_FOUNDATION("apple_foundation"),
  @SerialName("core_ai_macos_pipette") CORE_AI_MACOS_PIPETTE("core_ai_macos_pipette"),
  @SerialName("trt_edgellm") TRT_EDGELLM("trt_edgellm");

  override fun toString(): String = wire

  companion object {
    /** The type of a concrete [Runtime], the crate's `RuntimeType::of`. Exhaustive, so a new [Runtime] subtype fails to compile until classified. */
    fun of(runtime: Runtime): RuntimeType =
      when (runtime) {
        is LlamacppApkPipette -> LLAMACPP_APK_PIPETTE
      }
  }
}
