package ai.liquid.pipette.plantypes

import java.math.BigDecimal
import java.math.BigInteger
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

// The canonical descriptor form: pipette-mgmt's `crates/pipette-plan-types/src/descriptor.rs` (`canonical_json`), ported as iOS ports it
// in `ios/Pipette/Pipette/PlanTypes/Descriptor.swift`. Only the rendering: this client sends descriptors and never addresses one by digest, so the
// digest helpers stay on the platforms that need them.

/**
 * Canonical, compact JSON, the crate's `canonical_json`: object keys sorted at every depth, no insignificant whitespace, and each leaf as
 * `serde_json` writes it. Array order is kept, since it carries meaning.
 *
 * The server canonicalizes a descriptor before it stores it, so sending this form keeps the stored value byte-identical to the sent one, and it is
 * the string iOS and the CLI send for the same value.
 *
 * Leaves follow serde, not kotlinx:
 * - a string escapes `"`, `\` and the C0 controls only, so a `/` stays bare (Android's framework `org.json` writes `\/`) and non-ASCII text is
 *   written as itself;
 * - keys sort by code point, the order the crate's byte-wise sort over UTF-8 gives, where Kotlin's own `String` order is by UTF-16 unit;
 * - an integer is written as its digits, and a decimal in serde's shortest form (`1.0` stays `1.0`, `1e20` rather than kotlinx's `1.0E20`), so an
 *   integral float and an integer stay distinct as they do in the crate.
 */
fun canonicalJson(value: JsonElement): String = StringBuilder().also { writeCanonical(value, it) }.toString()

private fun writeCanonical(value: JsonElement, out: StringBuilder) {
  when (value) {
    is JsonObject -> {
      out.append('{')
      value.keys.sortedWith(CODE_POINT_ORDER).forEachIndexed { index, key ->
        if (index > 0) out.append(',')
        quoteJson(key, out)
        out.append(':')
        writeCanonical(value.getValue(key), out)
      }
      out.append('}')
    }
    is JsonArray -> {
      out.append('[')
      value.forEachIndexed { index, item ->
        if (index > 0) out.append(',')
        writeCanonical(item, out)
      }
      out.append(']')
    }
    // Before the primitive arm: JsonNull is a JsonPrimitive whose content reads "null".
    is JsonNull -> out.append("null")
    is JsonPrimitive -> if (value.isString) quoteJson(value.content, out) else out.append(literal(value.content))
  }
}

/** Code-point order, which is the crate's order: Rust sorts the UTF-8 bytes, and UTF-8 preserves code-point order where UTF-16 does not. */
private val CODE_POINT_ORDER: Comparator<String> = Comparator { a, b ->
  var i = 0
  var j = 0
  var result = 0
  while (result == 0 && i < a.length && j < b.length) {
    val x = a.codePointAt(i)
    val y = b.codePointAt(j)
    result = x.compareTo(y)
    i += Character.charCount(x)
    j += Character.charCount(y)
  }
  if (result != 0) result else (a.length - i).compareTo(b.length - j)
}

private val INTEGER = Regex("0|-?[1-9][0-9]*")
private val I64_MIN: BigInteger = BigInteger.valueOf(Long.MIN_VALUE)
private val U64_MAX: BigInteger = BigInteger(ULong.MAX_VALUE.toString())

/**
 * A bare literal: `true`, `false`, or a number. An integer serde holds as `i64` or `u64` keeps its digits; anything else (a fraction, an exponent, or
 * an integer past both widths, which serde reads as `f64`) is written as serde writes a float.
 */
private fun literal(content: String): String =
  when {
    content == "true" || content == "false" -> content
    INTEGER.matches(content) -> {
      val integer = BigInteger(content)
      if (integer in I64_MIN..U64_MAX) integer.toString() else serdeFloat(content.toDouble())
    }
    else -> serdeFloat(content.toDouble())
  }

/**
 * A finite `f64` as `serde_json` 1.0.154+ writes it (the `zmij` crate's layout over the shortest round-trip digits): decimal notation, with a `.0` on
 * an integral value, while the decimal point falls within 16 digits of the start and no more than 5 places before it; an exponent such as `1e+20` or
 * `1.5e-7` otherwise. A non-finite value is `null`, as serde writes one.
 *
 * The digits are Kotlin's shortest round-trip form, which the JVM guarantees from JDK 19. Android's runtime has not always matched it for every
 * value, and the smallest subnormal is `4.9e-324` here where `zmij` writes `5e-324`; no descriptor this client sends carries a float, so neither
 * difference is reached.
 */
internal fun serdeFloat(value: Double): String {
  if (!value.isFinite()) return "null"
  val negative = value < 0 || (value == 0.0 && 1.0 / value < 0)
  val decimal = BigDecimal(value.toString()).abs().stripTrailingZeros()
  val digits = decimal.unscaledValue().toString()
  // `value` is `digits × 10^k`; `point` is where the decimal point falls, counted from the first digit.
  val k = -decimal.scale()
  val point = digits.length + k
  val body =
    when {
      k >= 0 && point <= MAX_DECIMAL_POINT -> digits + "0".repeat(k) + ".0"
      point in 1..MAX_DECIMAL_POINT -> digits.substring(0, point) + "." + digits.substring(point)
      point in (MIN_DECIMAL_POINT + 1)..0 -> "0." + "0".repeat(-point) + digits
      digits.length == 1 -> digits + exponent(point - 1)
      else -> digits.substring(0, 1) + "." + digits.substring(1) + exponent(point - 1)
    }
  return if (negative) "-$body" else body
}

/** A decimal exponent as `ryu` writes it: signed only when positive (`e+20`), bare when negative (`e-7`). */
private fun exponent(value: Int): String = if (value >= 0) "e+$value" else "e$value"

/** The widest decimal point position `ryu` writes without an exponent. */
private const val MAX_DECIMAL_POINT = 16

/** One past the deepest leading-zero run `ryu` writes without an exponent: `0.00001` is decimal, `1e-6` is not. */
private const val MIN_DECIMAL_POINT = -5

/**
 * A JSON string as `serde_json` quotes one: `"` and `\` escaped, the C0 controls by their short escape or as `\u00XX` in lowercase hex, and every
 * other character, `/` and non-ASCII included, written as itself.
 */
private fun quoteJson(value: String, out: StringBuilder) {
  out.append('"')
  for (c in value) {
    when (c) {
      '"' -> out.append("\\\"")
      '\\' -> out.append("\\\\")
      '\n' -> out.append("\\n")
      '\r' -> out.append("\\r")
      '\t' -> out.append("\\t")
      '\b' -> out.append("\\b")
      '\u000C' -> out.append("\\f")
      else -> if (c < ' ') out.append("\\u%04x".format(c.code)) else out.append(c)
    }
  }
  out.append('"')
}
