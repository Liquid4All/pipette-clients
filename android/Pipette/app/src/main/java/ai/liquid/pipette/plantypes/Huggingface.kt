package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable

// HuggingFace coordinates: pipette-mgmt's `crates/pipette-plan-types/src/huggingface.rs`, mirrored as iOS mirrors it in
// `ios/Pipette/Pipette/PlanTypes/Huggingface.swift`.

private val HF_SEGMENT = Regex("[A-Za-z0-9][A-Za-z0-9._-]*")
private val HF_REVISION = Regex("[A-Za-z0-9][A-Za-z0-9._/-]*")
private val REPO_SUBPATH_SEGMENT = Regex("[A-Za-z0-9._-]+")

/** A HuggingFace org segment, such as `LiquidAI`: the crate's `HfOrg`, `^[A-Za-z0-9][A-Za-z0-9._-]*$`. */
@Serializable(with = HfOrg.Serializer::class)
@ConsistentCopyVisibility
data class HfOrg private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): HfOrg = if (HF_SEGMENT.matches(value)) HfOrg(value) else throw ModelError.InvalidOrg()
  }

  object Serializer : KSerializer<HfOrg> by validatedStringSerializer("HfOrg", ::of)
}

/** A HuggingFace repo-name segment, such as `LFM2.5-350M-GGUF`: the crate's `HfRepoName`, the same rule as [HfOrg]. */
@Serializable(with = HfRepoName.Serializer::class)
@ConsistentCopyVisibility
data class HfRepoName private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): HfRepoName = if (HF_SEGMENT.matches(value)) HfRepoName(value) else throw ModelError.InvalidRepoName()
  }

  object Serializer : KSerializer<HfRepoName> by validatedStringSerializer("HfRepoName", ::of)
}

/**
 * A path inside a repo, a file (`Q4_K_M.gguf`) or a subdirectory (`variants/4bit`): the crate's `RepoSubpath`, slash-joined segments of
 * `[A-Za-z0-9._-]` with no empty segment. `.` and `..` match the segment class, so they are excluded by name, as the crate's
 * `is_relative_repo_subpath` does: a subpath is server-authored and joined onto a cache path that is later removed, so a traversal here would let a
 * claim name a directory tree for deletion.
 */
@Serializable(with = RepoSubpath.Serializer::class)
@ConsistentCopyVisibility
data class RepoSubpath private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): RepoSubpath = if (validate(value)) RepoSubpath(value) else throw ModelError.InvalidSubpath()

    private fun validate(value: String): Boolean = value.split('/').all { it != "." && it != ".." && REPO_SUBPATH_SEGMENT.matches(it) }
  }

  object Serializer : KSerializer<RepoSubpath> by validatedStringSerializer("RepoSubpath", ::of)
}

/**
 * A pin to a repo snapshot, a tag, branch or commit: the crate's `HfRevision`, `^[A-Za-z0-9][A-Za-z0-9._/-]*$`. `/` is allowed so a ref like
 * `refs/pr/1` validates; only the shape is checked, and HuggingFace resolves the rest.
 */
@Serializable(with = HfRevision.Serializer::class)
@ConsistentCopyVisibility
data class HfRevision private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): HfRevision = if (HF_REVISION.matches(value)) HfRevision(value) else throw ModelError.InvalidRevision()
  }

  object Serializer : KSerializer<HfRevision> by validatedStringSerializer("HfRevision", ::of)
}

/**
 * An access token for a gated or private repo, carried in the plan rather than read from the environment: the crate's `AuthToken`. Trimmed before the
 * check, as the crate's `sanitize(trim)` has it, so a token pasted with a trailing newline does not reach the `Authorization` header with it.
 *
 * [toString] renders `<redacted>`, as the crate's hand-written `Display` and `Debug` do, so interpolating a token, or a value holding one, cannot
 * publish it. [value] is the one door to the secret, which makes auditing where it can escape a search for `.value` on this type.
 */
@Serializable(with = AuthToken.Serializer::class)
class AuthToken private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = "<redacted>"

  override fun equals(other: Any?): Boolean = other is AuthToken && other.value == value

  override fun hashCode(): Int = value.hashCode()

  companion object {
    /** Discards the input rather than threading it into the error: see [ModelError.InvalidAuthToken]. */
    fun of(raw: String): AuthToken = rustTrim(raw).let { if (it.isNotEmpty()) AuthToken(it) else throw ModelError.InvalidAuthToken() }
  }

  object Serializer : KSerializer<AuthToken> by validatedStringSerializer("AuthToken", ::of)
}

/**
 * A HuggingFace repo coordinate: the crate's `HfRepo`, flattened into every HuggingFace source on the wire, so a model reads `{ "org": ...,
 * "repo_name": ... }` beside its files.
 *
 * Identity is the coordinate, so [authToken] is excluded from [equals] and [hashCode]: two references to the same weights must compare equal whether
 * or not one of them carries a credential, or a claim that ships a token would fail to match the model already on disk and fetch it twice under two
 * keys. The crate reaches the same place from the other direction: it derives `Eq` over every field but strips the token before anything is persisted
 * or keyed.
 */
data class HfRepo(
  val org: HfOrg,
  /** `repoName`, not `name`, matching the crate's `repo_name`: on a repo, a bare `name` reads as the name of the coordinate, not half the slug. */
  val repoName: HfRepoName,
  /**
   * A pin to a snapshot. Null resolves to the repo's default branch, latest and mutable, so a plan that wants reproducible weights sets it. Part of
   * the identity: it feeds [reference], and so the storage key, and two cells pinning different revisions do not collide on one entry.
   */
  val revision: HfRevision? = null,
  /** The credential for a gated repo, carried in the plan. Not part of the identity: see the type's KDoc. */
  val authToken: AuthToken? = null,
) {
  /** The canonical `org/repo_name` slug, HuggingFace's URL and CLI spelling: the crate's `Display`, which leaves the revision out. */
  override fun toString(): String = "$org/$repoName"

  /** The identity string, `org/repo_name[@revision]`, the crate's `reference()`: what a storage key is derived from, so the token is not in it. */
  val reference: String
    get() = revision?.let { "$this@$it" } ?: toString()

  /** The same coordinate with the credential dropped, the form persisted anywhere on disk. */
  val withoutAuthToken: HfRepo
    get() = copy(authToken = null)

  override fun equals(other: Any?): Boolean = other is HfRepo && other.org == org && other.repoName == repoName && other.revision == revision

  override fun hashCode(): Int = (org.hashCode() * 31 + repoName.hashCode()) * 31 + revision.hashCode()

  companion object {
    /**
     * Parses an `org/repo_name` string: the crate's `parse_org_repo`, the one parser across the workspace. Splits on the first `/`, then runs each
     * half through its own type, so `a/b/c` is refused as a repo name (`b/c` carries a `/`) exactly as the crate refuses it.
     */
    fun parseOrgRepo(orgRepo: String): HfRepo {
      val slash = orgRepo.indexOf('/')
      if (slash < 0) throw ModelError.RepoMissingSeparator()
      return HfRepo(HfOrg.of(orgRepo.substring(0, slash)), HfRepoName.of(orgRepo.substring(slash + 1)))
    }
  }
}
