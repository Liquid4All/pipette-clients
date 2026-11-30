@file:OptIn(ExperimentalSerializationApi::class)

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
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonDecoder

// A benchmark's corpus: pipette-mgmt's `crates/pipette-plan-types/src/dataset.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Dataset.swift`. The upstream pin, the artifact the management server repacks it into, and where a client downloads
// that artifact from.
//
// A client reads this. It never builds a corpus, so nothing here fetches an upstream or recomputes a tree digest. The pin travels with the
// definition rather than being trimmed to the two fields a download needs, as upstream carries it: the catalog entry is what says which corpus a
// result measured, and a client that dropped the provenance could not put it back.

private val GIT_OID = Regex("[0-9a-f]{40}")

/** The key [DatasetUpstream] is tagged on. */
private const val SOURCE = "source"
private val DATASET_PATH_SEGMENT = Regex("[A-Za-z0-9._-]+")

/**
 * A git object id, 40 lowercase hex characters: the crate's `GitOid`, for both the commit a pin names and the tree id a probe compares. A tag moves
 * and an abbreviation is ambiguous, so either would make a corpus nobody here owns unreproducible.
 */
@Serializable(with = GitOid.Serializer::class)
@ConsistentCopyVisibility
data class GitOid private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): GitOid = if (GIT_OID.matches(value)) GitOid(value) else throw ModelError.InvalidGitOid()
  }

  object Serializer : KSerializer<GitOid> by validatedStringSerializer("GitOid", ::of)
}

/**
 * A scheme-less `host/path` repository coordinate: the crate's `DatasetRepositoryUrl`. An `http(s)://` paste is trimmed and stripped first, the
 * crate's `strip_http_scheme`, so one upstream has one spelling; any other scheme is left for validation to refuse.
 *
 * Kept apart from a runtime's repository coordinate, as the crate keeps them: that one sanitizes infallibly, while a corpus upstream's validates,
 * since a coordinate that is not `host/path` makes the pin unresolvable.
 */
@Serializable(with = DatasetRepositoryUrl.Serializer::class)
@ConsistentCopyVisibility
data class DatasetRepositoryUrl private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    private val SCHEMES = listOf("https://", "http://")
    private val REPOSITORY_HOSTS = setOf("github.com")

    fun of(raw: String): DatasetRepositoryUrl {
      val value = sanitize(raw)
      return if (validate(value)) DatasetRepositoryUrl(value) else throw ModelError.InvalidRepositoryUrl()
    }

    private fun sanitize(raw: String): String {
      val trimmed = rustTrim(raw)
      return SCHEMES.firstOrNull { trimmed.startsWith(it) }?.let { trimmed.removePrefix(it) } ?: trimmed
    }

    /** The crate's `is_repository_coordinate`. */
    private fun validate(value: String): Boolean {
      val slash = value.indexOf('/')
      return slash > 0 && value.substring(0, slash) in REPOSITORY_HOSTS && slash + 1 < value.length && value.none(::isRustWhitespace)
    }
  }

  object Serializer : KSerializer<DatasetRepositoryUrl> by validatedStringSerializer("DatasetRepositoryUrl", ::of)
}

/**
 * A path relative to a repository root: the crate's `DatasetPath`, trimmed, then held to `is_dataset_path`. Its own type, as the crate keeps it,
 * rather than the HuggingFace repo subpath with the same rule: one names a path inside a model repo, the other inside a corpus upstream, and neither
 * should start meaning the other.
 */
@Serializable(with = DatasetPath.Serializer::class)
@ConsistentCopyVisibility
data class DatasetPath private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): DatasetPath {
      val value = rustTrim(raw)
      return if (validate(value)) DatasetPath(value) else throw ModelError.InvalidDatasetPath()
    }

    private fun validate(value: String): Boolean =
      value.isNotEmpty() && !value.startsWith("/") && value.split('/').all { it != "." && it != ".." && DATASET_PATH_SEGMENT.matches(it) }
  }

  object Serializer : KSerializer<DatasetPath> by validatedStringSerializer("DatasetPath", ::of)
}

/**
 * The layout a corpus is repacked into, named for the benchmark it serves: the crate's `CorpusFormat`. A closed enum, decoded strictly: a client that
 * cannot read the layout must fail at the catalog rather than half-way through a multi-hour traversal.
 */
@Serializable
enum class CorpusFormat {
  /** An uncompressed tar of `manifest.json`, `samples.jsonl` and content-addressed `media/`. */
  @SerialName("vl-spec-decode-corpus/1") VL_SPEC_DECODE_CORPUS_V1,

  /** An uncompressed tar of `manifest.json`, `samples.jsonl` and content-addressed `media/` for a `vlm_eval`'s prompts. */
  @SerialName("vlm-eval-corpus/1") VLM_EVAL_CORPUS_V1,
}

/**
 * The server-side reader of one upstream's layout, versioned: the crate's `DatasetAdapter`. Opaque to a client, since it names how the artifact was
 * produced rather than how to read it, but carried so a result's provenance is whole.
 */
@Serializable
enum class DatasetAdapter {
  /** MMSpec's `mmspec.jsonl` and `images/`. */
  @SerialName("mmspec@1") MMSPEC_V1,

  /** The evals server's `/samples` for one eval, dataset version and prompt profile. */
  @SerialName("evals-server@1") EVALS_SERVER_V1,
}

/**
 * Where a corpus lives upstream, pinned: the crate's `DatasetUpstream`, tagged on `source` like the model and runtime sources a plan carries.
 *
 * Each case writes its own tag, so a [Git] or [EvalsServer] encoded directly is the same object as one encoded as a [DatasetUpstream]: the crate's
 * cases are struct variants, with no untagged form. Read through the sealed reader the plugin would generate, which dispatches on the tag.
 */
@Serializable(with = DatasetUpstream.Serializer::class)
sealed interface DatasetUpstream {
  /**
   * Identity string for the pinned snapshot, `url@revision[:subpath]` or `evals-server:eval/version[?prompt_profile=p]`: the crate's `reference()`.
   */
  val reference: String

  /** Recorded, not interpreted. */
  val license: String?

  /** A git repository at one commit, narrowed to [subpath]. The optional fields are left out when unset, as the crate's `skip_serializing_if`. */
  @KeepGeneratedSerializer
  @Serializable(with = Git.Serializer::class)
  @SerialName("git")
  data class Git(
    val url: DatasetRepositoryUrl,
    val revision: GitOid,
    val subpath: DatasetPath? = null,
    val identity: GitOid,
    val digest: Sha256,
    override val license: String? = null,
  ) : DatasetUpstream {
    override val reference: String
      get() = subpath?.let { "$url@$revision:$it" } ?: "$url@$revision"

    /** The fields with `source` before them, however the value is reached. */
    object Serializer : KSerializer<Git> by TagWriting(SOURCE, generatedSerializer())
  }

  /**
   * The prompt samples the deployment's evals server serves for one eval, dataset version and prompt profile: the crate's
   * `DatasetUpstream::EvalsServer`.
   */
  @KeepGeneratedSerializer
  @Serializable(with = EvalsServer.Serializer::class)
  @SerialName("evals_server")
  data class EvalsServer(
    @SerialName("eval_id") val evalId: NonEmptyString,
    @SerialName("dataset_version") val datasetVersion: NonEmptyString,
    @SerialName("prompt_profile") val promptProfile: NonEmptyString? = null,
    val identity: Sha256,
    override val license: String? = null,
  ) : DatasetUpstream {
    override val reference: String
      get() = promptProfile?.let { "evals-server:$evalId/$datasetVersion?prompt_profile=$it" } ?: "evals-server:$evalId/$datasetVersion"

    /** The fields with `source` before them, however the value is reached. */
    object Serializer : KSerializer<EvalsServer> by TagWriting(SOURCE, generatedSerializer())
  }

  /**
   * The sealed reader the plugin would generate, tagged on `source`, and a writer that leaves the tag to each case, so it is written once. kotlinx
   * takes a hand-built sealed serializer's tag from the [Json] alone, so the reader runs under [PlanJson] with `source` as its discriminator, and
   * refuses as the generated one would.
   */
  object Serializer : KSerializer<DatasetUpstream> {
    @OptIn(InternalSerializationApi::class)
    private val reader: KSerializer<DatasetUpstream> =
      SealedClassSerializer(
        "ai.liquid.pipette.plantypes.DatasetUpstream",
        DatasetUpstream::class,
        arrayOf(Git::class, EvalsServer::class),
        arrayOf(Git.Serializer, EvalsServer.Serializer),
      )

    private val taggedOnSource: Json by lazy { Json(PlanJson) { classDiscriminator = SOURCE } }

    override val descriptor: SerialDescriptor = reader.descriptor

    override fun deserialize(decoder: Decoder): DatasetUpstream {
      val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
      return taggedOnSource.decodeFromJsonElement(reader, input.decodeJsonElement())
    }

    override fun serialize(encoder: Encoder, value: DatasetUpstream) =
      when (value) {
        is Git -> encoder.encodeSerializableValue(Git.Serializer, value)
        is EvalsServer -> encoder.encodeSerializableValue(EvalsServer.Serializer, value)
      }
  }
}

/**
 * A benchmark's corpus, as the catalog pins it and the server serves it: the crate's `Dataset`. Unknown fields are ignored, as the crate's copy
 * ignores them: this end reads a catalog it does not author, and a field a newer server adds should not make a definition unreadable to a client that
 * would otherwise run it correctly.
 */
@Serializable
data class Dataset(
  val format: CorpusFormat,
  val adapter: DatasetAdapter,
  /** sha256 of the packed tar: what a client verifies and submits back as `observation_dataset_digest`. */
  val digest: Sha256,
  val bytes: @Serializable(StrictULong::class) ULong,
  /** The one subset of the upstream this corpus keeps, as the adapter names it (`GQA`, `CharXiv`); absent is the whole upstream. */
  val subset: String? = null,
  val upstream: DatasetUpstream,
  /**
   * Where to download the packed tar, as the server's `GET /benchmarks/{id}` stamps it: a server-relative path (`/datasets/{benchmark_id}`). Null
   * because the catalog entry itself carries no URL and the server adds it on the way out; a definition read from somewhere that did not has no
   * corpus to pull, a failure at run time rather than at parse time, since the pin is still what it says it is.
   */
  val url: NonEmptyString? = null,
)
