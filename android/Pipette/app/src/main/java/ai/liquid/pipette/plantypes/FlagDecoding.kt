package ai.liquid.pipette.plantypes

import kotlinx.serialization.ExperimentalSerializationApi
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerializationException
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNames
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonTransformingSerializer

// The decode machinery every plan-types flag wire form shares: `deny_unknown_fields`, which serde gives the crate for free and [PlanJson] does not,
// mirrored as iOS mirrors it in `ios/Pipette/Pipette/PlanTypes/FlagDecoding.swift`. It has no crate module because it needs none there: a serde
// attribute is not a module. The flag families live one per file beside their crate's: `RuntimeFlags.kt` for `cell/runtime_flags.rs`,
// `BenchmarkFlags.kt` for `cell/benchmark_flags.rs`, and `ModelFlags.kt` for `cell/model_flags.rs`.

/**
 * A field the wire form does not declare. [RuntimeFlagRef], [ModelFlagRef], [BenchmarkFlagRef] and [ReadinessOverrides] are all
 * `deny_unknown_fields`, and [PlanJson] ignores an unknown key everywhere else, as the crate's other types do.
 *
 * Stricter than the crate in one corner, as iOS is: a field the crate declares and an Android ref does not is refused here whatever its value, so
 * `"threads": null` or `"raw": []`, which the crate reads as unset, is an unknown field on this client. Only a hand-written body spells an unset knob
 * that way; the crate's own writer omits it.
 */
class UnknownFlagField(val name: String, known: Collection<String>) :
  SerializationException("unknown field ${escapedQuoted(name)}, expected one of ${known.joinToString { "`$it`" }}")

/**
 * `serializer` with every key its descriptor does not name refused at decode, as `#[serde(deny_unknown_fields)]` refuses it. A key in [absorbed] is
 * accepted and dropped before the fields are read, so it is never written back: the crate's `doomloop`, declared only so an old job still reads.
 *
 * Built on the generated serializer (`@KeepGeneratedSerializer`), so the field list is the class's own and cannot drift from a parallel set. A
 * field's [JsonNames] alternatives are known too, as a serde `alias` is to `deny_unknown_fields`; the refusal lists the primary names only.
 */
@OptIn(ExperimentalSerializationApi::class)
class DenyUnknownFields<T : Any>(serializer: KSerializer<T>, private val absorbed: Set<String> = emptySet()) :
  JsonTransformingSerializer<T>(serializer) {
  private val names = (0 until descriptor.elementsCount).map(descriptor::getElementName)
  private val known =
    names.toSet() +
      (0 until descriptor.elementsCount).flatMap { index ->
        descriptor.getElementAnnotations(index).filterIsInstance<JsonNames>().flatMap { it.names.asList() }
      }

  override fun transformDeserialize(element: JsonElement): JsonElement {
    val fields = element as? JsonObject ?: return element
    fields.keys.firstOrNull { it !in known && it !in absorbed }?.let { throw UnknownFlagField(it, names) }
    return if (absorbed.any { it in fields }) JsonObject(fields - absorbed) else fields
  }
}
