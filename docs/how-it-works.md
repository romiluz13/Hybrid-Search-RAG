# How it works

```mermaid
flowchart LR
  files[Files] --> chunks[(chunks)]
  chunks --> v[Vector index<br>embeddings by MongoDB]
  chunks --> t[Text index]
  chunks -. optional .-> r[(relations)]
  q[Question] --> v & t
  v & t --> f["$rankFusion"]
  f -. "$graphLookup" .-> r
  f --> c[Check against live data]
  c --> a[Answer with checked citations]
```

## One copy of the text

| Collection | Holds |
|---|---|
| `documents` | One per source, with the ingest that readers should see |
| `chunks` | The text, once, with its heading path and metadata |
| `relations` | One row per relation found in a chunk |
| `memories`, `messages` | Facts about users, and conversations |

Embeddings live in the search index when MongoDB creates them, so there is no second store to keep in step.

## Readers never see half a document

1. New chunks are written next to the old ones, marked with the id of this ingest. Unchanged chunks are kept and get the new id too.
2. The ingest waits until both search indexes return every chunk with that id.
3. One update on the document switches readers to the new version.
4. The old chunks are removed.

If the process dies, readers keep the old version, and the next ingest or `hybridrag doctor` cleans up. The tests kill an ingest half way and check this.

## Results are checked against live data

A search index trails the database by a moment. After the indexes answer, the same pipeline looks up each document and applies your filter again to the live chunk. A chunk that was just deleted, replaced or moved to another tenant is not returned.

## The graph applies the same filter at every step

Each relation carries the metadata of its chunk, and `$graphLookup` gets the full filter in `restrictSearchWithMatch`. A walk cannot pass through a relation you may not see. A name you may not see looks like a name that does not exist.

## Choices that came from measurements

- **Hybrid leans on vectors, 0.9 to 0.1.** With `voyage-4-large`, giving words more weight than that was worse on every set we tried. See the [numbers](../README.md#measured).
- **Reranking is off by default.** In our tests `rerank-3` helped on one public dataset and hurt on another.
- **`$scoreFusion` weights are written as an expression.** On MongoDB 9.0.9, `combination.weights` had no effect in our tests with `minMaxScaler`.

The decisions are in [docs/adr](adr/README.md).
