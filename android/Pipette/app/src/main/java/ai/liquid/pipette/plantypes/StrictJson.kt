package ai.liquid.pipette.plantypes

import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive

/**
 * The deepest nesting `serde_json` reads: its recursion limit refuses a value whose arrays and objects nest 128 deep. kotlinx's tree reader recurses
 * once per level, so a body nested deeper overflows the stack, an [Error] no refusal handler catches.
 *
 * The bound covers the whole body, one of the corners where [StrictJsonSyntax] is stricter than serde.
 */
internal const val MAX_DEPTH = 127

/**
 * A JSON syntax check as strict as `serde_json`'s parser, run on a body before kotlinx reads it. kotlinx's tree reader takes text serde refuses: a
 * raw control character in a string, and a bare token that is no JSON value (`NaN`, `01`, `.5`, `+1`, `'a'`). Under a key the mirror ignores, nothing
 * else would catch them, so a body the server refuses would read here. It also bounds the nesting at [MAX_DEPTH] before anything recurses.
 *
 * Stricter than serde in three corners, each under a key a plain struct ignores, whose value serde skips without building it: there it applies no
 * depth limit, reads a `\u` escape without checking for a lone surrogate, and takes a number too large for an `f64` (`1e400`). This check refuses all
 * three anywhere, as serde does wherever it builds the value: in a key, in a field it reads, and in every member of an internally tagged or flattened
 * type, which buffers its keys first (a benchmark definition, a model source). No plan nests 128 deep, and mgmt writes from Rust values, which hold
 * neither of the others.
 *
 * The types this check guards are stricter than serde in two more corners, both on such buffered content, where serde reads a value from its buffer
 * more loosely than from text: a tag given as an integer variant index (`"source": 0` for the first variant), and a unit enum written as a one-key
 * map (`"flavor": {"android-arm64-v8": null}`). The mirror refuses both, since a tag and a unit enum are strings here; mgmt writes each as its
 * string.
 *
 * Looser than serde in one: its fast float parser refuses a few finite spellings within an ulp of `f64::MAX` (`1.7976931348623158e308`, the maximum
 * written out as an integer) that Java rounds to [Double.MAX_VALUE]; this check refuses only a number that is infinite as a [Double]. serde's cutoff
 * depends on the digits written, not the value, so matching it would mean porting its parser, and mgmt writes the maximum only as
 * `1.7976931348623157e308`, which both read.
 *
 * A single forward pass with an explicit stack of open containers, so no input can overflow the stack. A refusal names the rule in serde's words and,
 * for a whole text, the line and column it stopped at, as serde does (lines from 1, columns in UTF-8 bytes); it never names the text.
 */
@Suppress("TooManyFunctions") // one small function per JSON production, as a hand-written lexer has
internal class StrictJsonSyntax private constructor(private val text: String, private val wholeText: Boolean) {
  private var at = 0
  /** The open containers, innermost last; empty for a bare number, which opens none. */
  private val open = if (wholeText) CharArray(MAX_DEPTH) else NO_CONTAINERS
  private var depth = 0

  private fun checkAll() {
    whitespace()
    value()
    while (depth > 0) {
      whitespace()
      val inObject = open[depth - 1] == '{'
      val closer = if (inObject) '}' else ']'
      when {
        atEnd() -> refuse(if (inObject) "EOF while parsing an object" else "EOF while parsing a list")
        peek() == closer -> {
          at++
          depth--
        }
        peek() == ',' -> {
          at++
          whitespace()
          when {
            atEnd() -> refuse("EOF while parsing a value")
            peek() == closer -> refuse("trailing comma")
          }
          if (inObject) member()
          value()
        }
        else -> refuse("expected `,` or `$closer`")
      }
    }
    whitespace()
    if (!atEnd()) refuse("trailing characters")
  }

  private fun checkOneNumber() {
    number()
    if (!atEnd()) refuse("expected value")
  }

  /** One value, or the opening of a container, whose first member the loop goes on to read rather than recursing into. */
  private fun value() {
    var opened = true
    while (opened) {
      opened =
        when (peek()) {
          '{' -> enter('{', '}')
          '[' -> enter('[', ']')
          '"' -> string().let { false }
          't' -> literal("true").let { false }
          'f' -> literal("false").let { false }
          'n' -> literal("null").let { false }
          else -> number().let { false }
        }
    }
  }

  /** Opens a container; true when it holds a first member for [value] to read next, false when it closed at once. */
  private fun enter(container: Char, closer: Char): Boolean {
    if (depth == MAX_DEPTH) refuse("recursion limit exceeded")
    open[depth++] = container
    at++
    whitespace()
    val empty = peek() == closer
    when {
      empty -> {
        at++
        depth--
      }
      atEnd() -> refuse(if (container == '{') "EOF while parsing an object" else "EOF while parsing a list")
      container == '{' -> member()
    }
    return !empty
  }

  /** An object member's key and colon, leaving the value to [value]. */
  private fun member() {
    if (peek() != '"') refuse("key must be a string")
    string()
    whitespace()
    if (atEnd()) refuse("EOF while parsing an object")
    if (peek() != ':') refuse("expected `:`")
    at++
    whitespace()
  }

  private fun string() {
    at++
    while (true) {
      if (at >= text.length) refuse("EOF while parsing a string")
      val char = text[at]
      when {
        char == '"' -> {
          at++
          return
        }
        char == '\\' -> escape()
        char < ' ' -> refuse("control character (\\u0000-\\u001F) found while parsing a string")
        char.isHighSurrogate() && at + 1 < text.length && text[at + 1].isLowSurrogate() -> at += 2
        char.isSurrogate() -> refuse("invalid unicode code point")
        else -> at++
      }
    }
  }

  private fun escape() {
    at++
    when (if (at < text.length) text[at] else refuse("EOF while parsing a string")) {
      '"',
      '\\',
      '/',
      'b',
      'f',
      'n',
      'r',
      't' -> at++
      'u' -> {
        val unit = hexEscape()
        when {
          unit.isLowSurrogate() -> refuse("lone trailing surrogate in hex escape")
          unit.isHighSurrogate() -> {
            if (!text.startsWith("\\u", at)) refuse("lone leading surrogate in hex escape")
            at++
            if (!hexEscape().isLowSurrogate()) refuse("lone leading surrogate in hex escape")
          }
        }
      }
      else -> refuse("invalid escape")
    }
  }

  /** The four hex digits after a `u`, with [at] on the `u`; leaves [at] after them. */
  private fun hexEscape(): Char {
    val digits = text.substring(at + 1, minOf(at + HEX_DIGITS + 1, text.length))
    if (digits.length != HEX_DIGITS || !digits.all(::isHexDigit)) refuse("invalid escape")
    at += HEX_DIGITS + 1
    return digits.toInt(HEX_RADIX).toChar()
  }

  private fun isHexDigit(char: Char): Boolean = char in '0'..'9' || char.lowercaseChar() in 'a'..'f'

  /** `true`, `false` or `null`, whose first letter [value] has matched; serde names a wrong letter an ident it expected. */
  private fun literal(word: String) {
    for (letter in word) {
      if (atEnd()) refuse("EOF while parsing a value")
      if (text[at] != letter) refuse("expected ident")
      at++
    }
  }

  /**
   * JSON's number grammar, `-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?`. What follows it is the caller's to check, so `01` is refused as a `1`
   * where a separator belongs.
   */
  private fun number() {
    val start = at
    if (peek() == '-') at++
    when (peek()) {
      '0' -> at++
      in '1'..'9' -> digits()
      else -> refuse(if (atEnd()) "EOF while parsing a value" else "expected value")
    }
    if (peek() == '.') {
      at++
      if (peek() !in '0'..'9') refuse("invalid number")
      digits()
    }
    if (peek() == 'e' || peek() == 'E') {
      at++
      if (peek() == '+' || peek() == '-') at++
      if (peek() !in '0'..'9') refuse("invalid number")
      digits()
    }
    if (text.substring(start, at).toDouble().isInfinite()) refuse("number out of range")
  }

  private fun digits() {
    while (peek() in '0'..'9') at++
  }

  private fun whitespace() {
    while (peek() in WHITESPACE) at++
  }

  /** The character at [at], or [END] past the end of the text. */
  private fun peek(): Char = if (at < text.length) text[at] else END

  private fun atEnd(): Boolean = at >= text.length

  /**
   * Refuses with `rule` and, for a whole text, where the check stopped: the 1-based column of the character at [at], or the last column at the end of
   * the text, as serde reports a position. A position is a count, never a character of the text.
   */
  private fun refuse(rule: String): Nothing {
    if (!wholeText) throw SerializationException(rule)
    val stop = minOf(at, text.length)
    val lineStart = text.lastIndexOf('\n', stop - 1) + 1
    val line = 1 + text.substring(0, lineStart).count { it == '\n' }
    val column = text.substring(lineStart, stop).toByteArray(Charsets.UTF_8).size + if (stop < text.length) 1 else 0
    throw SerializationException("$rule at line $line column $column")
  }

  companion object {
    private const val HEX_DIGITS = 4
    private const val HEX_RADIX = 16

    /** The stack of a bare number's check, which opens no container: shared, so checking a tree's literal allocates none. */
    private val NO_CONTAINERS = CharArray(0)

    /** A character no JSON text holds outside a string, standing for the end of the input. */
    private const val END = '\u0000'

    /** JSON's whitespace: four characters, where Kotlin's and Rust's own sets are wider. */
    private const val WHITESPACE = " \t\n\r"

    /** Refuses `text` unless it is one JSON value that `serde_json` would parse. */
    fun check(text: String) = StrictJsonSyntax(text, wholeText = true).checkAll()

    /**
     * Refuses `text` unless it is one bare JSON number, as serde would read it: for a tree's non-string literal, which stands for a number and
     * nothing else. Checking it as a whole text would take a container or a quoted string there, at a depth that starts again from zero. It opens no
     * container, so it allocates no stack of them, and a refusal names no position: a tree's literal has none in any text.
     */
    fun checkNumber(text: String) = StrictJsonSyntax(text, wholeText = false).checkOneNumber()
  }
}

/**
 * For a tree handed to the element overload of [decodePlan], which may have been built by hand rather than parsed from text [StrictJsonSyntax]
 * checked (the text overload skips this walk, since the text check covers it): refuses a key or string holding a UTF-16 surrogate without its pair, a
 * literal that is no bare JSON number, and nesting past [MAX_DEPTH], each as serde would refuse the text the tree stands for. A worklist rather than
 * recursion, so a deep tree cannot overflow the stack here.
 */
internal fun refuseWhatSerdeWouldNotParse(root: JsonElement) {
  val pending = ArrayDeque<Pair<JsonElement, Int>>().apply { add(root to 0) }
  while (pending.isNotEmpty()) {
    val (element, depth) = pending.removeLast()
    when (element) {
      is JsonObject -> {
        if (depth + 1 > MAX_DEPTH) throw SerializationException("recursion limit exceeded")
        element.forEach { (key, value) ->
          refuseLoneSurrogate(key)
          pending.add(value to depth + 1)
        }
      }
      is JsonArray -> {
        if (depth + 1 > MAX_DEPTH) throw SerializationException("recursion limit exceeded")
        element.forEach { pending.add(it to depth + 1) }
      }
      is JsonPrimitive -> refusePrimitive(element)
    }
  }
}

private fun refusePrimitive(primitive: JsonPrimitive) {
  when {
    primitive.isString -> refuseLoneSurrogate(primitive.content)
    primitive is JsonNull || primitive.content == "true" || primitive.content == "false" -> Unit
    else -> StrictJsonSyntax.checkNumber(primitive.content)
  }
}

private fun refuseLoneSurrogate(text: String) {
  var i = 0
  while (i < text.length) {
    val char = text[i]
    val paired = char.isHighSurrogate() && i + 1 < text.length && text[i + 1].isLowSurrogate()
    if (char.isSurrogate() && !paired) throw SerializationException("invalid unicode code point: a lone surrogate")
    i += if (paired) 2 else 1
  }
}

/**
 * `text` with every control or non-ASCII character escaped: a line feed, carriage return or tab as `\n`, `\r` or `\t`, any other as `\u{hex}` of its
 * code point (a lone surrogate included), so it can neither forge a log line nor hide a character. The one escape table the mirror has.
 *
 * Left unquoted, with quotes and backslashes as they are, for a whole refusal message, which may carry a value the format quoted. With `quoted`, a
 * quote and a backslash are escaped too and the result is wrapped in quotes, for one refused value inside a message ([escapedQuoted]).
 */
internal fun escapedText(text: String, quoted: Boolean = false): String = buildString {
  if (quoted) append('"')
  text.codePoints().forEach { codePoint ->
    when {
      quoted && codePoint == '"'.code -> append("\\\"")
      quoted && codePoint == '\\'.code -> append("\\\\")
      codePoint == '\n'.code -> append("\\n")
      codePoint == '\r'.code -> append("\\r")
      codePoint == '\t'.code -> append("\\t")
      codePoint in PRINTABLE_ASCII -> appendCodePoint(codePoint)
      else -> append("\\u{").append(Integer.toHexString(codePoint)).append('}')
    }
  }
  if (quoted) append('"')
}
