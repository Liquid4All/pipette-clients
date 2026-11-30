package ai.liquid.pipette.plantypes

import java.io.File
import java.math.BigDecimal
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.jsonObject
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * The contract fixtures `pipette-contract` also reads: every example round-trips through the Kotlin mirror, unless it holds a variant
 * `android/contract-refusals.json` refuses; and what the crate derives from the examples, this client derives too. The Android port of
 * `ios/Pipette/PipetteTests/ContractTests.swift`, test for test.
 *
 * How each section is read and written is [ContractSections]; this file is the machinery. Each test collects every miss and fails once with all of
 * them, as Swift Testing records an issue per example and carries on.
 */
class ContractTest {

  @Test
  fun everyExampleRoundTripsOrHoldsARefusedVariant() {
    val examples = examples()
    require(examples.isNotEmpty()) { "variants.json names no examples" }
    val issues = mutableListOf<String>()
    for ((file, refusals) in examples.toSortedMap()) {
      check(file, fixtureText(file), refusals, ContractSections.roundTrip(file), issues)
    }
    report(issues)
  }

  /**
   * Every variant of every crate enum is mirrored here or refused, and nothing the crate lacks is mirrored or refused. An enum whose every example is
   * refused sits out, as `ios/gen-contract-variants.py` skips one, and a discriminant names every variant. The variants come from `variants.json`;
   * what the mirror accepts from [ContractSections].
   */
  @Test
  fun everyVariantTheCrateHasIsMirroredOrRefused() {
    val variants = derived("variants.json").jsonObject
    val refused = examples().filterValues { it.isNotEmpty() }.keys
    val mirrored = ContractSections.mirroredVariants()
    val issues = mutableListOf<String>()
    for ((enumName, held) in variants.toSortedMap()) {
      val files = held.jsonObject.values.flatMap { files -> (files as JsonArray).map { (it as JsonPrimitive).content } }.toSet()
      val expected = held.jsonObject.keys - refusals[enumName]?.keys.orEmpty()
      val have = mirrored[enumName]
      when {
        refused.containsAll(files) -> if (have != null) issues += "$enumName: every example is refused, so drop its mirror or a refusal"
        have == null -> issues += "$enumName: no Kotlin type mirrors it; mirror $expected, or refuse its variants"
        have != expected -> issues += "$enumName: mirrors ${have.sorted()}, where the crate has ${expected.sorted()} unrefused"
      }
    }
    (mirrored.keys - variants.keys).forEach { issues += "$it is mirrored but is no crate enum" }
    for ((enumName, refusal) in refusals.toSortedMap()) {
      val lacks = refusal.keys - (variants[enumName] as? JsonObject)?.keys.orEmpty()
      if (lacks.isNotEmpty()) issues += "contract-refusals.json refuses $enumName variants the crate lacks: ${lacks.sorted()}"
    }
    for ((enumName, names) in ContractSections.discriminants()) {
      val all = (variants[enumName] as? JsonObject)?.keys.orEmpty()
      if (names != all) issues += "$enumName: its discriminant names ${names.sorted()}, where the crate has ${all.sorted()}"
    }
    report(issues)
  }

  /**
   * `params.json`: the parameters a submission declares for each benchmark example. An example holding a refused variant (such as `vlm_eval` or
   * `asr_eval`) has no Kotlin mirror and is skipped.
   */
  @Test
  fun everyBenchmarkDeclaresTheCratesParams() {
    val recorded = derived("params.json").jsonObject
    require(recorded.isNotEmpty()) { "params.json records no benchmark" }
    val refused = examples().filterValues { it.isNotEmpty() }.keys
    val issues = mutableListOf<String>()
    for ((file, expected) in (recorded - refused).toSortedMap()) {
      val declared = refusal { ContractSections.declaredParams(fixtureText(file)) }
      declared.fold(
        onSuccess = { if (!same(it, expected)) issues += "$file declares $it, where the crate declares $expected" },
        onFailure = { issues += "$file: ${it.message}" },
      )
    }
    report(issues)
  }

  /** `sampling.json`: what each sample of each eval example draws under, as the crate's engines write it into a request. */
  @Test
  fun everyEvalSampleDrawsUnderTheCratesSampling() {
    val recorded = derived("sampling.json").jsonObject
    require(recorded.isNotEmpty()) { "sampling.json records no eval" }
    val issues = mutableListOf<String>()
    for ((file, samples) in recorded.toSortedMap()) {
      val drawn = refusal { ContractSections.sampling(fixtureText(file), samples.jsonObject.keys) }
      drawn.fold(
        onSuccess = { got ->
          for ((id, expected) in samples.jsonObject.toSortedMap()) {
            val sample = got[id]
            if (sample == null || !same(sample, expected)) issues += "$file $id draws under $sample, where the crate draws under $expected"
          }
        },
        onFailure = { issues += "$file: ${it.message}" },
      )
    }
    report(issues)
  }

  /** `evals.json`: the evals this client knows are the crate's `KnownEvalId`, each spelled and sampled as the crate spells and samples it. */
  @Test
  fun everyKnownEvalIsTheCratesAtItsTemperature() {
    val recorded = derived("evals.json").jsonObject
    require(recorded.isNotEmpty()) { "evals.json records no eval" }
    val issues = mutableListOf<String>()
    val known = KnownEvalId.entries.associateBy { it.wire }
    (known.keys - recorded.keys).forEach { issues += "KnownEvalId has $it, which the crate does not know" }
    for ((id, temperature) in recorded.toSortedMap()) {
      val eval = known[id]
      val read = decodePlan(EvalId.serializer(), JsonPrimitive(id).toString())
      when {
        eval == null -> issues += "the crate knows $id, which KnownEvalId does not"
        read != EvalId.Known(eval) -> issues += "$id reads as $read, not as the known $eval"
        !same(JsonPrimitive(eval.samplingTemperature), temperature) ->
          issues += "$id samples at ${eval.samplingTemperature}, where the crate samples at $temperature"
      }
    }
    report(issues)
  }

  /**
   * `knobs.json`: each flags example takes every knob the crate's variant accepts, with the value the crate read it with, and refuses every other
   * knob this client's ref declares, tried with each value the crate accepts it with anywhere. A knob the crate adds to a cell this client carries is
   * then a miss here, where it would otherwise be a claim this client refuses at decode.
   */
  @Test
  fun everyFlagsExampleTakesTheCratesKnobs() {
    val recorded = derived("knobs.json").jsonObject
    val declared = ContractSections.declaredKnobs()
    val examples = examples().filterKeys { it.substringBefore('/') in declared }
    val issues = (examples.keys - recorded.keys).map { "knobs.json does not record $it" }.toMutableList()
    val values = recorded.values.flatMap { it.jsonObject.entries }.groupBy({ it.key }, { it.value })
    readable(examples.filterKeys { it in recorded }).forEach { (file, roundTrip) ->
      val authored = readJson(fixture(file))
      val accepted = recorded.getValue(file).jsonObject
      for ((knob, value) in accepted.toSortedMap()) {
        val read = read(Field.setting("/$knob", value, authored), roundTrip)
        val kept = read.getOrNull()?.let { (it as? JsonObject)?.get(knob) }
        if (kept == null || !same(kept, value)) issues += "$file: the crate takes $knob = $value, which reads as ${describe(read)}"
      }
      for (knob in (declared.getValue(file.substringBefore('/')) - accepted.keys).sorted()) {
        val tried = values[knob].orEmpty()
        val taken = tried.firstOrNull { read(Field.setting("/$knob", it, authored), roundTrip).isSuccess }
        when {
          tried.isEmpty() -> issues += "$file: declares $knob, which the crate takes on no flags example"
          taken != null -> issues += "$file: takes $knob = $taken, where the crate's variant refuses $knob"
        }
      }
    }
    report(issues)
  }

  /**
   * `defaults.json`: each field an example may leave out reads as the crate reads it, and every other field is required here too, but for the fields
   * `android/contract-differences.json` says this client reads otherwise, which must still.
   */
  @Test
  fun everyOmittedFieldReadsAsTheCrateReadsIt() {
    val recorded = derived("defaults.json").jsonObject
    val differences = readJson(File(root, "android/contract-differences.json")).jsonObject.mapValues { (_, v) -> v.jsonObject.toMutableMap() }
    val issues = mutableListOf<String>()
    readable(examples()).forEach { (file, roundTrip) ->
      val omittable = recorded[file]?.jsonObject ?: JsonObject(emptyMap())
      issues += omissionIssues(file, roundTrip, omittable, differences[file] ?: mutableMapOf())
    }
    val unread = differences.filterValues { it.isNotEmpty() }
    if (unread.isNotEmpty()) issues += "contract-differences.json names fields this test never reads: $unread"
    report(issues)
  }

  /** Each field of `file` left out in turn, against what the crate reads; a field in `differences` is consumed and must read otherwise. */
  private fun omissionIssues(
    file: String,
    roundTrip: (String) -> String,
    omittable: JsonObject,
    differences: MutableMap<String, JsonElement>,
  ): List<String> {
    val authored = readJson(fixture(file))
    return Field.pointers(authored).mapNotNull { pointer ->
      val difference = differences.remove(pointer)
      val without = Field.setting(pointer, null, authored)
      val read = read(without, roundTrip)
      val expected = omitted(omittable[pointer], pointer, without, file)
      val matches = read.getOrNull()?.let { got -> expected != null && same(got, expected) } ?: (expected == null)
      when {
        difference != null && matches -> "$file: $pointer reads as the crate reads it now, so drop it from contract-differences.json ($difference)"
        difference == null && !matches -> "$file: without $pointer, reads as ${describe(read)}, where the crate reads ${expected ?: "a refusal"}"
        else -> null
      }
    }
  }

  /** `bounds.json`: the values at and past each bounded field are accepted and refused as the crate accepts and refuses them. */
  @Test
  fun everyBoundIsWhereTheCrateHasIt() {
    val recorded = derived("bounds.json").jsonObject
    require(recorded.isNotEmpty()) { "bounds.json tries no field" }
    val examples = examples()
    val issues = recorded.keys.filter { it !in examples }.map { "bounds.json: $it is no example" }.toMutableList()
    readable(examples.filterKeys { it in recorded }).forEach { (file, roundTrip) ->
      val authored = readJson(fixture(file))
      recorded.getValue(file).jsonObject.toSortedMap().forEach { (pointer, bounds) ->
        issues += boundIssues(file, pointer, bounds.jsonObject, authored, roundTrip)
      }
    }
    report(issues)
  }

  /** The accepted values at `pointer` must read back as tried, and the refused ones must not read at all. */
  private fun boundIssues(file: String, pointer: String, bounds: JsonObject, authored: JsonElement, roundTrip: (String) -> String): List<String> {
    val accepted =
      (bounds["accepted"] as? JsonArray).orEmpty().mapNotNull { value ->
        val tried = Field.setting(pointer, value, authored)
        val read = read(tried, roundTrip)
        if (read.getOrNull()?.let { same(it, tried) } == true) null else "$file: $pointer = $value reads as ${describe(read)}"
      }
    val refused =
      (bounds["refused"] as? JsonArray).orEmpty().mapNotNull { value ->
        val read = read(Field.setting(pointer, value, authored), roundTrip)
        if (read.isSuccess) "$file: $pointer = $value is refused by the crate, but reads as ${describe(read)}" else null
      }
    return accepted + refused
  }

  /**
   * The examples this client reads (no refusal, not a write-only section), sorted, each with its reader; never none, or a test would pass on nothing.
   */
  private fun readable(examples: Map<String, List<String>>): List<Pair<String, (String) -> String>> =
    examples
      .toSortedMap()
      .filterValues { it.isEmpty() }
      .keys
      .mapNotNull { file -> ContractSections.decoded(file)?.let { file to it } }
      .also { require(it.isNotEmpty()) { "no example among ${examples.keys} is one this client reads" } }

  /** Every example, with the refusals of the variants it holds. */
  private fun examples(): Map<String, List<String>> {
    val held =
      derived("variants.json").jsonObject.flatMap { (enumName, variants) ->
        variants.jsonObject.flatMap { (variant, files) ->
          val reason = refusals[enumName]?.get(variant)?.let { "$enumName.$variant: $it" }
          (files as JsonArray).map { (it as JsonPrimitive).content to reason }
        }
      }
    return held.groupBy({ it.first }, { it.second }).mapValues { (_, reasons) -> reasons.filterNotNull() }
  }

  private fun check(file: String, json: String, refusals: List<String>, roundTrip: (String) -> String, issues: MutableList<String>) {
    if (refusals.isNotEmpty()) {
      if (refusal { roundTrip(json) }.isSuccess) issues += "$file is refused (${refusals.joinToString("; ")}) but decodes"
      return
    }
    val encoded =
      refusal { roundTrip(json) }
        .getOrElse { error ->
          // A fixture holds no secret, so the test may say what decodePlan keeps out of a refusal: kotlinx's own reason, field path and all.
          val raw = ContractSections.rawRefusal(file, json)?.let { " (kotlinx: $it)" }.orEmpty()
          issues += "$file does not decode: ${error.message}$raw. Mirror its variants, or refuse one."
          return
        }
    if (!same(Json.parseToJsonElement(encoded), Json.parseToJsonElement(json))) issues += "$file re-encodes differently: $encoded"
  }

  /** `value` read and written back, or why it was refused. */
  private fun read(value: JsonElement, roundTrip: (String) -> String): Result<JsonElement> = refusal {
    Json.parseToJsonElement(roundTrip(value.toString()))
  }

  /**
   * What `block` returns, or the refusal it threw: a decode refusal or one of the mirror's typed errors, which all extend [IllegalArgumentException].
   * Anything else (a null dereference, an assertion, a plain `require` this test made) is a bug in the mirror or in the test, not the crate's
   * refusal, so it propagates and fails the test.
   */
  private inline fun <T> refusal(block: () -> T): Result<T> =
    try {
      Result.success(block())
    } catch (error: IllegalArgumentException) {
      if (!isRefusal(error)) throw error
      Result.failure(error)
    }

  private fun isRefusal(error: IllegalArgumentException): Boolean =
    error is SerializationException ||
      error is ModelError ||
      error is RuntimeFlagsError ||
      error is ModelFlagsError ||
      error is BenchmarkFlagsError ||
      error is RunSpecError

  /** What `without` reads as by its `defaults.json` entry; null, a refusal, when the field is required and so has none. */
  private fun omitted(entry: JsonElement?, pointer: String, without: JsonElement, file: String): JsonElement? =
    when {
      entry == null -> null
      entry is JsonPrimitive && entry.isString && entry.content == "absent" -> without
      else -> {
        val default = (entry as? JsonObject)?.takeIf { it.size == 1 }?.get("default")
        requireNotNull(default) { "defaults.json: $file $pointer is $entry, neither \"absent\" nor a default" }
        Field.setting(pointer, default, without)
      }
    }

  private fun describe(read: Result<JsonElement>): String = read.fold({ it.toString() }, { "a refusal (${it.message})" })

  private fun report(issues: List<String>) {
    if (issues.isNotEmpty()) fail("${issues.size} contract misses:\n" + issues.joinToString("\n"))
  }

  companion object {
    /**
     * The repo root, as a path relative to the directory Gradle runs unit tests from (the module's), which `app/build.gradle.kts` passes so the
     * task's inputs name no absolute path; the same `../../..` when run without it.
     */
    private val root: File =
      File(System.getProperty("pipette.repoRoot") ?: "../../..").canonicalFile.also {
        assertTrue("no contract fixtures under $it", File(it, "crates/pipette-contract/fixtures").isDirectory)
      }

    private val fixtures = File(root, "crates/pipette-contract/fixtures")

    /**
     * `android/contract-refusals.json`: by crate enum, each variant this client refuses with why. Its shape is checked once, so a malformed entry
     * fails naming itself rather than as a cast error, or as a refusal silently not read.
     */
    private val refusals: Map<String, Map<String, String>> by lazy {
      val read = readJson(File(root, "android/contract-refusals.json")) as? JsonObject ?: throw AssertionError("contract-refusals.json is no object")
      val bad = mutableListOf<String>()
      val refusals =
        read.mapValues { (enumName, variants) ->
          (variants as? JsonObject)
            ?.mapNotNull { (variant, reason) ->
              val why = (reason as? JsonPrimitive)?.takeIf { it.isString && it.content.isNotBlank() }?.content
              if (why == null) bad += "$enumName.$variant is $reason, not a reason"
              why?.let { variant to it }
            }
            ?.toMap()
            .also { if (it == null) bad += "$enumName is $variants, not an object of variants" }
            .orEmpty()
        }
      if (bad.isNotEmpty()) fail("contract-refusals.json:\n" + bad.joinToString("\n"))
      refusals
    }

    internal fun fixture(file: String): File = File(fixtures, file)

    /** The example `file`, a `<section>/<name>.json` label, as text: for a test that starts from one. */
    internal fun fixtureText(file: String): String = fixture(file).readText()

    internal fun derived(name: String): JsonElement = readJson(File(fixtures, name))

    internal fun readJson(file: File): JsonElement = Json.parseToJsonElement(file.readText())

    /**
     * Structural equality, as iOS compares `NSDictionary` but stricter: objects by keys whatever their order, numbers by exact decimal value (`1`
     * equals `1.0`, where `NSNumber` compares through a double), and a string or a boolean equal only to its own kind (`NSNumber` takes `true` for
     * `1`).
     */
    internal fun same(a: JsonElement, b: JsonElement): Boolean =
      when {
        a is JsonObject && b is JsonObject -> a.keys == b.keys && a.all { (k, v) -> same(v, b.getValue(k)) }
        a is JsonArray && b is JsonArray -> a.size == b.size && a.indices.all { same(a[it], b[it]) }
        a is JsonNull || b is JsonNull -> a is JsonNull && b is JsonNull
        a is JsonPrimitive && b is JsonPrimitive -> samePrimitive(a, b)
        else -> false
      }

    private fun samePrimitive(a: JsonPrimitive, b: JsonPrimitive): Boolean {
      if (a.isString || b.isString) return a.isString && b.isString && a.content == b.content
      val x = numeric(a)
      val y = numeric(b)
      return if (x != null && y != null) x.compareTo(y) == 0 else a.content == b.content
    }

    private fun numeric(p: JsonPrimitive): BigDecimal? = p.contentOrNull?.toBigDecimalOrNull()
  }
}

/** A field of an example by its JSON pointer, as `pipette-contract`'s `fields` names it: reached through objects only, never into an array. */
private object Field {
  fun pointers(value: JsonElement, at: String = ""): List<String> {
    val obj = value as? JsonObject ?: return emptyList()
    return obj.toSortedMap().flatMap { (key, field) ->
      val pointer = at + "/" + key.replace("~", "~0").replace("/", "~1")
      listOf(pointer) + pointers(field, pointer)
    }
  }

  /** `value` with `pointer`'s field set to `field`, or without it when `field` is null. */
  fun setting(pointer: String, field: JsonElement?, value: JsonElement): JsonElement {
    val keys = pointer.split("/").drop(1).map { it.replace("~1", "/").replace("~0", "~") }
    return set(keys, field, value, pointer)
  }

  private fun set(keys: List<String>, field: JsonElement?, value: JsonElement, pointer: String): JsonElement {
    val obj = value as? JsonObject ?: error("$pointer is in no object")
    val key = keys.firstOrNull() ?: error("$pointer is in no object")
    val updated = obj.toMutableMap()
    if (keys.size == 1) {
      if (field == null) updated.remove(key) else updated[key] = field
    } else {
      val inner = obj[key] ?: error("$pointer is in no object")
      updated[key] = set(keys.drop(1), field, inner, pointer)
    }
    return JsonObject(updated)
  }
}
