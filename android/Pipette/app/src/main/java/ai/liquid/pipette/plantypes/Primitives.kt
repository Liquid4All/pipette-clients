// The layer's shared decode and escape helpers live together, one small function per serde rule (TooManyFunctions).
@file:Suppress("TooManyFunctions")

package ai.liquid.pipette.plantypes

import kotlinx.serialization.KSerializer
import kotlinx.serialization.Serializable
import kotlinx.serialization.SerializationException
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonPrimitive

// The value layer's primitives: pipette-mgmt's `crates/pipette-plan-types/src/text.rs` (the free-text strings) and `numbers.rs` (the
// counts), mirrored as iOS mirrors them in `ios/Pipette/Pipette/PlanTypes/Primitives.swift`. The crate's `ids.rs` holds the plan domain's own ids
// (job, plan, campaign, model key, preauth key), none of which this mirror carries. Beside them, the two things every file of the layer builds on:
// [ValidatedString], the stand-in for the crate's `nutype` wrappers, and [ModelError], one hierarchy where the crate declares
// an error per type. The principal ids are `Principal.kt`, the HuggingFace coordinates `Huggingface.kt`, and the paths, URLs and digests
// `Location.kt`.

/**
 * A string newtype that validates at construction and on decode, so an invalid value is unrepresentable: rejected at the boundary, never caught by a
 * later pass. The Kotlin analog of the crate's `nutype` wrappers and of Swift's `ValidatedString`.
 *
 * A conformer has a private constructor, a `companion` whose `of` sanitizes, validates or throws, and a nested `Serializer` built from
 * [validatedStringSerializer].
 */
interface ValidatedString {
  val value: String
}

/**
 * The [KSerializer] for a [ValidatedString] conformer: a bare string on the wire, built through `construct` on decode, so the rule runs on every
 * decode as it does on every construction. A refusal surfaces as a [SerializationException] carrying the [ModelError]'s message, as a serde
 * deserialize error carries the crate's.
 */
fun <T : ValidatedString> validatedStringSerializer(name: String, construct: (String) -> T): KSerializer<T> =
  object : KSerializer<T> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.$name", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): T = decodeChecked { construct(decoder.decodeString()) }

    override fun serialize(encoder: Encoder, value: T) = encoder.encodeString(value.value)
  }

/**
 * Rust's `str::trim`: strips the Unicode `White_Space` set from both ends, and nothing else. The two sets differ in both directions, so neither trim
 * stands in for the other: Kotlin's [String.trim] also strips the C0 separators U+001C to U+001F, which Rust keeps, and keeps U+0085 (NEXT LINE),
 * which Rust strips. U+200B is in neither set.
 */
fun rustTrim(value: String): String = value.trim(::isRustWhitespace)

/** Whether `char` is in Rust's `White_Space` set, the one [rustTrim] strips. Each code point is spelled as an escape, since most are invisible. */
internal fun isRustWhitespace(char: Char): Boolean =
  when (char) {
    // TAB, LINE FEED, LINE TABULATION, FORM FEED, CARRIAGE RETURN
    in '\u0009'..'\u000D',
    // SPACE
    '\u0020',
    // NEXT LINE
    '\u0085',
    // NO-BREAK SPACE
    '\u00A0',
    // OGHAM SPACE MARK
    '\u1680',
    // EN QUAD through HAIR SPACE
    in '\u2000'..'\u200A',
    // LINE SEPARATOR
    '\u2028',
    // PARAGRAPH SEPARATOR
    '\u2029',
    // NARROW NO-BREAK SPACE
    '\u202F',
    // MEDIUM MATHEMATICAL SPACE
    '\u205F',
    // IDEOGRAPHIC SPACE
    '\u3000' -> true
    else -> false
  }

/**
 * A string the crate types `NonEmptyString`: the rule lives on the type, so no construction path can bypass it. The crate's rule is `is_not_blank`,
 * so a value of whitespace alone is refused too, though one that is not is kept verbatim, padding and all.
 */
@Serializable(with = NonEmptyString.Serializer::class)
@ConsistentCopyVisibility
data class NonEmptyString private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(value: String): NonEmptyString = if (rustTrim(value).isNotEmpty()) NonEmptyString(value) else throw ModelError.EmptyValue()
  }

  object Serializer : KSerializer<NonEmptyString> by validatedStringSerializer("NonEmptyString", ::of)
}

/** A string the crate types `NonEmptyTrimmedString`: trimmed, then refused when nothing is left, so a padded value reads back bare. */
@Serializable(with = NonEmptyTrimmedString.Serializer::class)
@ConsistentCopyVisibility
data class NonEmptyTrimmedString private constructor(override val value: String) : ValidatedString {
  override fun toString(): String = value

  companion object {
    fun of(raw: String): NonEmptyTrimmedString {
      val value = rustTrim(raw)
      return if (value.isNotEmpty()) NonEmptyTrimmedString(value) else throw ModelError.EmptyValue()
    }
  }

  object Serializer : KSerializer<NonEmptyTrimmedString> by validatedStringSerializer("NonEmptyTrimmedString", ::of)
}

/**
 * The one serializer of a bounded integer: a count, a sampling knob, or [BatchSize]. Decoded as a long first, so a value past the bound is refused
 * rather than truncated; `kind` is the descriptor's, the width the value holds, and a refusal names the type.
 */
internal fun <T> boundedIntegerSerializer(name: String, kind: PrimitiveKind, construct: (Long) -> T, raw: (T) -> Long): KSerializer<T> =
  object : KSerializer<T> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.$name", kind)

    override fun deserialize(decoder: Decoder): T = decodeChecked { construct(decodeJsonInteger(decoder, "a $name")) }

    override fun serialize(encoder: Encoder, value: T) = jsonEncoder(encoder).encodeLong(raw(value))
  }

/**
 * A count of at least one, in its warehouse column's `Int32` width: past the max it is refused, not wrapped. Decoded as a long first, so `2147483648`
 * is refused rather than truncated.
 */
@Serializable(with = PositiveCount.Serializer::class)
@ConsistentCopyVisibility
data class PositiveCount private constructor(val value: Int) : Comparable<PositiveCount> {
  override fun compareTo(other: PositiveCount): Int = value.compareTo(other.value)

  override fun toString(): String = value.toString()

  companion object {
    fun of(value: Long): PositiveCount =
      if (value in 1..Int.MAX_VALUE) PositiveCount(value.toInt())
      else throw ModelError.OutOfRange("PositiveCount must be between 1 and ${Int.MAX_VALUE}, got $value")
  }

  object Serializer : KSerializer<PositiveCount> by boundedIntegerSerializer("PositiveCount", PrimitiveKind.INT, ::of, { it.value.toLong() })
}

/** A count that may be zero, such as the tokens of an empty prompt; capped at `Int32.max` like [PositiveCount]. */
@Serializable(with = NonNegativeCount.Serializer::class)
@ConsistentCopyVisibility
data class NonNegativeCount private constructor(val value: Int) : Comparable<NonNegativeCount> {
  override fun compareTo(other: NonNegativeCount): Int = value.compareTo(other.value)

  override fun toString(): String = value.toString()

  companion object {
    /** The crate's `Default`. */
    val ZERO: NonNegativeCount = NonNegativeCount(0)

    fun of(value: Long): NonNegativeCount =
      if (value in 0..Int.MAX_VALUE) NonNegativeCount(value.toInt())
      else throw ModelError.OutOfRange("NonNegativeCount must be between 0 and ${Int.MAX_VALUE}, got $value")

    /** Trusted constructor, for a constant of this package already known to be in range; never for a value read from a plan. */
    internal fun validated(value: Int): NonNegativeCount = NonNegativeCount(value)
  }

  object Serializer : KSerializer<NonNegativeCount> by boundedIntegerSerializer("NonNegativeCount", PrimitiveKind.INT, ::of, { it.value.toLong() })
}

/**
 * A duration in whole seconds, at least one: the crate's `PositiveSeconds` (`u64 >= 1`), used for timeout knobs (`attempt_timeout_seconds`). Zero
 * would stop every attempt as it starts.
 */
@Serializable(with = PositiveSeconds.Serializer::class)
@ConsistentCopyVisibility
data class PositiveSeconds private constructor(val value: ULong) : Comparable<PositiveSeconds> {
  override fun compareTo(other: PositiveSeconds): Int = value.compareTo(other.value)

  override fun toString(): String = value.toString()

  companion object {
    fun of(value: ULong): PositiveSeconds =
      if (value >= 1uL) PositiveSeconds(value) else throw ModelError.OutOfRange("PositiveSeconds must be at least 1, got $value")
  }

  object Serializer : KSerializer<PositiveSeconds> {
    override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.PositiveSeconds", PrimitiveKind.LONG)

    override fun deserialize(decoder: Decoder): PositiveSeconds = decodeChecked { of(StrictULong.deserialize(decoder)) }

    override fun serialize(encoder: Encoder, value: PositiveSeconds) = StrictULong.serialize(encoder, value.value)
  }
}

/**
 * JSON's integer grammar as serde reads an integer: no quotes, no fraction, no exponent, and no `-0`, which `serde_json` reads as the float `-0.0`
 * and so refuses for every integer type.
 */
private val JSON_INTEGER = Regex("0|-?[1-9][0-9]*")

/** JSON's number grammar, what serde reads into an `f64`. */
private val JSON_NUMBER = Regex("-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?")

/**
 * The literal of the bare JSON number a numeric field holds, checked against `grammar`. kotlinx reads a quoted `"5"` as the number 5 with lenient
 * parsing off, an exponent `1e2` as an integer, and a double through Java's parser (`0.5d`, `0x1p-1`); serde refuses each of them, so every number
 * the mirror decodes is read here rather than through the decoder's own `decodeLong` or `decodeDouble`. The refusal names the token's kind, never its
 * text.
 */
private fun jsonNumberLiteral(decoder: Decoder, grammar: Regex, expected: String): String {
  val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
  val primitive = input.decodeJsonElement() as? JsonPrimitive
  return primitive?.takeUnless { it is JsonNull || it.isString }?.content?.takeIf(grammar::matches)
    ?: throw SerializationException("invalid type: expected $expected, got ${jsonKind(primitive)}")
}

private fun jsonKind(primitive: JsonPrimitive?): String =
  when {
    primitive == null -> "an object or array"
    primitive is JsonNull -> "null"
    primitive.isString -> "a string"
    primitive.content == "true" || primitive.content == "false" -> "a boolean"
    JSON_INTEGER.matches(primitive.content) -> "an integer"
    JSON_NUMBER.matches(primitive.content) -> "a non-integer number"
    else -> "a token that is not JSON"
  }

/**
 * An integer, refused when it is not one or is past the [Long] range, so a bound is never checked against a wrapped value. `expected` names the
 * target in the refusal of a value past that range.
 */
internal fun decodeJsonInteger(decoder: Decoder, expected: String = "an integer"): Long {
  val literal = jsonNumberLiteral(decoder, JSON_INTEGER, "an integer")
  return literal.toLongOrNull() ?: throw pastIntegerRange(literal, expected)
}

/**
 * The refusal of an integer literal past the range of the `expected` type, worded as serde words it. `serde_json` holds a JSON integer as a `u64` or,
 * when negative, an `i64`: one that fits is `invalid value: integer`, echoing the literal, at most 20 digits the grammar already checked; one that
 * fits neither it has read as a float, so it is `invalid type: floating point`, and the literal, which may be any length, is left out.
 */
private fun pastIntegerRange(literal: String, expected: String): SerializationException {
  val heldAsInteger = if (literal.startsWith('-')) literal.toLongOrNull() != null else literal.toULongOrNull() != null
  return if (heldAsInteger) {
    SerializationException("invalid value: integer $literal, expected $expected")
  } else {
    SerializationException("invalid type: floating point, expected $expected")
  }
}

/** A number, integer or not. */
internal fun decodeJsonDouble(decoder: Decoder): Double = jsonNumberLiteral(decoder, JSON_NUMBER, "a number").toDouble()

/**
 * `true` or `false`, bare and lowercase. kotlinx reads the string `"true"` as a boolean, and its `booleanOrNull` ignores case, so `TRUE` would read
 * too; serde refuses both.
 */
internal fun decodeJsonBoolean(decoder: Decoder): Boolean {
  val input = decoder as? JsonDecoder ?: throw SerializationException("plan types are read from JSON only")
  val primitive = input.decodeJsonElement() as? JsonPrimitive
  return when (primitive?.takeUnless { it.isString }?.content) {
    "true" -> true
    "false" -> false
    else -> throw SerializationException("invalid type: expected a boolean, got ${jsonKind(primitive)}")
  }
}

/** [UInt] as the crate's `u32` reads it: a bare integer in range, never a quoted one. Writes as [UInt]'s own serializer does. */
object StrictUInt : KSerializer<UInt> {
  override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.StrictUInt", PrimitiveKind.LONG)

  override fun deserialize(decoder: Decoder): UInt {
    val value = decodeJsonInteger(decoder, "a u32")
    return if (value in 0..UInt.MAX_VALUE.toLong()) value.toUInt() else throw SerializationException("invalid value: integer $value, expected a u32")
  }

  override fun serialize(encoder: Encoder, value: UInt) = UInt.serializer().serialize(encoder, value)
}

/** [ULong] as the crate's `u64` reads it: a bare integer in range, never a quoted one. */
object StrictULong : KSerializer<ULong> {
  override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.StrictULong", PrimitiveKind.LONG)

  override fun deserialize(decoder: Decoder): ULong {
    val literal = jsonNumberLiteral(decoder, JSON_INTEGER, "an integer")
    return literal.toULongOrNull() ?: throw pastIntegerRange(literal, "a u64")
  }

  override fun serialize(encoder: Encoder, value: ULong) = ULong.serializer().serialize(encoder, value)
}

/** [Boolean] as serde reads `bool`: bare `true` or `false`. */
object StrictBoolean : KSerializer<Boolean> {
  override val descriptor: SerialDescriptor = PrimitiveSerialDescriptor("ai.liquid.pipette.plantypes.StrictBoolean", PrimitiveKind.BOOLEAN)

  override fun deserialize(decoder: Decoder): Boolean = decodeJsonBoolean(decoder)

  override fun serialize(encoder: Encoder, value: Boolean) = encoder.encodeBoolean(value)
}

/** Runs a decode whose rule throws [ModelError], surfacing the refusal as the [SerializationException] the format expects. */
inline fun <T> decodeChecked(block: () -> T): T =
  try {
    block()
  } catch (error: ModelError) {
    throw SerializationException(error.message, error)
  }

/**
 * Plan-types construction and parse failures, in one hierarchy where the crate declares an error per type (`HfRepoError`, `BenchmarkIdError`, the
 * `nutype` errors), as Swift's `ModelError` does. Each names the rule it enforces. The wording is the crate's only where a message says so (the
 * `HfRepoError` prefixes, `VaultPathError::Shape`); elsewhere it is the mirror's own, since a `nutype` error renders the type and rule in words no
 * client needs to match, and nothing compares the two texts. A refusal names the type and its rule and never the refused value, as the crate's do: a
 * field of any type can be handed a pasted URL or token (a path for the wrong source variant, a token in a revision), and any part of one can be a
 * credential. [escapedQuoted] remains for the unknown flag key and the unknown benchmark type.
 */
sealed class ModelError(message: String) : IllegalArgumentException(message) {
  class RepoMissingSeparator : ModelError("HF repo must be in the form `org/repo_name`")

  class InvalidOrg : ModelError("invalid HF org")

  class InvalidRepoName : ModelError("invalid HF repo name")

  class InvalidSubpath : ModelError("invalid repo subpath")

  class InvalidRelativePath : ModelError("path must be store-relative")

  class InvalidAbsolutePath : ModelError("path must be absolute")

  /**
   * Names nothing, as the crate's refusal of a URL-shaped value does: any part of a URL (its userinfo, a presigned query, a fragment token, even what
   * reads as its scheme in a typo) can carry a credential.
   */
  class InvalidResourceUrl : ModelError("not an http(s)/file URL")

  class InvalidRevision : ModelError("invalid HF revision")

  class InvalidSha256 : ModelError("invalid sha256 digest")

  class EmptyValue : ModelError("expected a non-empty value")

  /** Deliberately payload-free: the rejected input is the token, and an error message is exactly where it must not surface. */
  class InvalidAuthToken : ModelError("the HF access token is empty")

  class InvalidBenchmarkId : ModelError("benchmark id must match [A-Za-z0-9][A-Za-z0-9_.-]*")

  class InvalidClientId : ModelError("client id must match [A-Za-z0-9_-]+")

  class InvalidGitOid : ModelError("not a full git object id")

  /** Names nothing, as [InvalidResourceUrl]: a pasted repository URL can carry userinfo. */
  class InvalidRepositoryUrl : ModelError("not a `host/path` repository coordinate")

  class InvalidDatasetPath : ModelError("invalid dataset path")

  class InvalidVaultResourceId : ModelError("vault resource id must be `vault_` then [A-Za-z0-9_-]")

  class InvalidVaultPrincipalId : ModelError("principal id must start with `org_` or `user_`, then [A-Za-z0-9_-]")

  /** The route itself is wrong. Names nothing, as the crate's `VaultPathError::Shape`: a pasted vault URL can carry userinfo or a signed query. */
  class InvalidVaultPath : ModelError("a vault path is `/vault/resources/{resource_id}/content`, relative to the server")

  /**
   * The route is right and the id inside it is not, the crate's `VaultPathError::ResourceId`. Names the rule and not the id, which is a segment of a
   * value that may be a pasted URL.
   */
  class InvalidVaultPathResourceId : ModelError("vault resource id must start with `vault_`, then [A-Za-z0-9_-]")

  /**
   * A number outside the range its wire type allows. The message names the type or field and the bound, and echoes the number only as the digits the
   * JSON integer grammar already checked; its wording is the mirror's, not a `nutype` error's.
   */
  class OutOfRange(message: String) : ModelError(message)
}

/** Space through `~`: the characters [escapedText] writes as themselves, but for a quote and a backslash when it quotes. */
internal val PRINTABLE_ASCII = ' '.code..'~'.code

/** The most code points of a refused value [escapedQuoted] echoes: enough to recognize it, and a bound on a message a plan author controls. */
internal const val MAX_ECHOED_CODE_POINTS = 64

/**
 * `value` quoted with every control or non-ASCII character, quote and backslash escaped by [escapedText]'s one table, so a refused key or type can
 * neither forge a log line nor hide a zero-width character. A value past [MAX_ECHOED_CODE_POINTS] is cut there, and `...` after the closing quote
 * marks the cut, so a megabyte value does not make a megabyte message.
 */
fun escapedQuoted(value: String): String {
  val cut = value.length > MAX_ECHOED_CODE_POINTS && value.codePointCount(0, value.length) > MAX_ECHOED_CODE_POINTS
  val shown = if (cut) value.substring(0, value.offsetByCodePoints(0, MAX_ECHOED_CODE_POINTS)) else value
  return escapedText(shown, quoted = true) + if (cut) "..." else ""
}
