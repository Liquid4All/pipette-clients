package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable

// Where an artifact is, and what it must hash to: pipette-mgmt's `crates/pipette-plan-types/src/location.rs`, mirrored as iOS mirrors it
// in `ios/Pipette/Pipette/PlanTypes/Location.swift`.

/**
 * The crate's `^(https?|file)://.+`, which is anchored at the start alone and whose `.` does not match a newline: so a scheme, then one character
 * that is not `\n`, then anything. [Regex.matches] anchors both ends, hence the trailing `.*`.
 */
private val RESOURCE_URL = Regex("(https?|file)://[^\\n].*", RegexOption.DOT_MATCHES_ALL)
private val SHA256 = Regex("[0-9a-f]{64}")

/** A fetchable resource URL: the crate's `ResourceUrl`, trimmed and then held to `^(https?|file)://.+`, so a padded URL reads back bare. */
@Serializable(with = ResourceUrl.Serializer::class)
@ConsistentCopyVisibility
data class ResourceUrl private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): ResourceUrl {
      val value = rustTrim(raw)
      return if (RESOURCE_URL.matches(value)) ResourceUrl(value) else throw ModelError.InvalidResourceUrl()
    }
  }

  object Serializer : KSerializer<ResourceUrl> by validatedStringSerializer("ResourceUrl", ::of)
}

/**
 * Where the management server serves a vault artifact, relative to the server: `/vault/resources/{resource_id}/content`, the crate's `VaultPath`. A
 * path, not an absolute URL: the client already holds the one server it registered with, and a plan that named a host could send a signed fetch
 * anywhere. Held as its [resourceId], as the crate holds it, so [value] is always the canonical route and a padded id reads back without its padding.
 */
@Serializable(with = VaultPath.Serializer::class)
@ConsistentCopyVisibility
data class VaultPath private constructor(val resourceId: VaultResourceId) : ValidatedString {
  override val value: String = PREFIX + resourceId.value + SUFFIX

  override fun toString(): String = value

  companion object {
    private const val PREFIX = "/vault/resources/"
    private const val SUFFIX = "/content"

    /**
     * The crate's `FromStr`: trimmed, then the route is judged before the id, so the refusal says which was wrong, [ModelError.InvalidVaultPath] for
     * the route and [ModelError.InvalidVaultPathResourceId] for the id. Neither names any of `raw`, which may be a pasted URL.
     */
    fun of(raw: String): VaultPath {
      val id = innerId(rustTrim(raw)) ?: throw ModelError.InvalidVaultPath()
      val sanitized = VaultResourceId.sanitize(id)
      return if (VaultResourceId.validate(sanitized)) VaultPath(VaultResourceId.of(sanitized)) else throw ModelError.InvalidVaultPathResourceId()
    }

    private fun innerId(value: String): String? =
      if (value.startsWith(PREFIX) && value.endsWith(SUFFIX) && value.length >= PREFIX.length + SUFFIX.length) {
        value.substring(PREFIX.length, value.length - SUFFIX.length)
      } else {
        null
      }
  }

  object Serializer : KSerializer<VaultPath> by validatedStringSerializer("VaultPath", ::of)
}

/** The crate's `strip_leading_current_dir`: a redundant `./` is dropped so a stored path is normalized. Shared by both path types. */
private fun strippingLeadingCurrentDir(raw: String): String = raw.removePrefix("./")

/** Both separators, as the crate's `split(['/', '\\'])` does: splitting on `/` alone would let a Windows-authored `a\..\b` past the check. */
private fun segments(value: CharSequence): List<String> = value.split('/', '\\')

/** `C:`: an ASCII drive letter followed by a colon. */
private fun hasDriveLetterPrefix(value: String): Boolean = value.length >= 2 && value[0].isAsciiLetter() && value[1] == ':'

private fun Char.isAsciiLetter(): Boolean = this in 'a'..'z' || this in 'A'..'Z'

private fun isPathSeparator(char: Char): Boolean = char == '/' || char == '\\'

private fun noTraversal(segments: List<String>): Boolean = segments.all { it.isNotEmpty() && it != "." && it != ".." }

/**
 * A portable, store-relative filesystem path: the crate's `RelativePath`. Mirrors `is_relative_fs_path`: rejects empty, `~`, a leading `/`, a Windows
 * drive or UNC prefix, and any empty, `.` or `..` segment.
 */
@Serializable(with = RelativePath.Serializer::class)
@ConsistentCopyVisibility
data class RelativePath private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): RelativePath {
      val value = strippingLeadingCurrentDir(raw)
      return if (validate(value)) RelativePath(value) else throw ModelError.InvalidRelativePath()
    }

    private fun validate(value: String): Boolean = value.isNotEmpty() && !hasRootPrefix(value) && noTraversal(segments(value))

    /** Home, a leading `/` (which covers the UNC `//server` form too), a UNC `\\\\`, or a Windows drive: anything that roots the path. */
    private fun hasRootPrefix(value: String): Boolean =
      value.startsWith("~") || value.startsWith("/") || value.startsWith("\\\\") || hasDriveLetterPrefix(value)
  }

  object Serializer : KSerializer<RelativePath> by validatedStringSerializer("RelativePath", ::of)
}

/**
 * An absolute host path: the crate's `AbsolutePath`. Mirrors `is_absolute_path`: Unix `/…`, UNC, or a Windows drive, with no `~` and no `.` or `..`
 * segment.
 */
@Serializable(with = AbsolutePath.Serializer::class)
@ConsistentCopyVisibility
data class AbsolutePath private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): AbsolutePath {
      val value = strippingLeadingCurrentDir(raw)
      return if (validate(value)) AbsolutePath(value) else throw ModelError.InvalidAbsolutePath()
    }

    private fun validate(value: String): Boolean {
      val body = if (value.isEmpty() || value.startsWith("~")) null else body(value)
      // A root with nothing after it is still absolute; anything after it carries the same no-traversal rule.
      return body != null && (body.isEmpty() || noTraversal(segments(body)))
    }

    /** What follows the root of an absolute path, or null when `value` has no root this type accepts. */
    private fun body(value: String): String? {
      val unc = value.startsWith("\\\\") || value.startsWith("//")
      // `C:/…` or `C:\…`: the colon alone is not absolute.
      val drive = hasDriveLetterPrefix(value) && value.length > DRIVE_LENGTH && isPathSeparator(value[DRIVE_LENGTH])
      return when {
        // UNC names a server and a share; an empty one is not a host path.
        unc -> value.substring(UNC_PREFIX_LENGTH).takeIf { rest -> segments(rest).take(2).all { it.isNotEmpty() } }
        value.startsWith("/") -> value.substring(1)
        drive -> value.substring(DRIVE_LENGTH + 1)
        else -> null
      }
    }

    /** `C:`, before the separator a drive-rooted path needs. */
    private const val DRIVE_LENGTH = 2
    private const val UNC_PREFIX_LENGTH = 2
  }

  object Serializer : KSerializer<AbsolutePath> by validatedStringSerializer("AbsolutePath", ::of)
}

/** A lowercase hex SHA-256 digest, `^[0-9a-f]{64}$`. Verifies a download; a local file is identified by its path instead. */
@Serializable(with = Sha256.Serializer::class)
@ConsistentCopyVisibility
data class Sha256 private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): Sha256 = if (SHA256.matches(value)) Sha256(value) else throw ModelError.InvalidSha256()
  }

  object Serializer : KSerializer<Sha256> by validatedStringSerializer("Sha256", ::of)
}
