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
| `removed` | Versions removed in the last two minutes |
| `hybridrag_meta` | Which index definitions were applied |

When MongoDB creates the embeddings, it also stores them and keeps them in step with the text, in a collection of its own on the same cluster. Your code never handles a vector.

## Readers never see half a document

1. An ingest claims the document for a minute at a time, so two processes cannot write it together.
2. The new version is written next to the old one, with its own chunks and relations. The two share nothing.
3. The ingest waits until both search indexes return every new chunk.
4. One update on the document switches readers to the new version.
5. The old version is removed.

A search first reads which versions are unfinished or were just removed, and leaves them out inside both indexes and at every step of a graph walk. Search indexes lag a moment behind the data, so without this the chunks of a removed document could take the places of others. If an ingest or delete disturbs a running search, the search runs again.

A delete hides the document in one update, removes its chunks and relations, and removes the document last. If it is cut off, the next ingest of that source or `hybridrag doctor` finishes it.

If the process dies between any two steps, the document says what was going on. The next ingest or `hybridrag doctor` completes the new version or removes it. The tests kill ingests before and after the switch and check this.

## Results are checked against live data

A search index trails the database by a moment. After the indexes answer, the same pipeline looks up each document and applies your filter again to the live chunk. A chunk that was just deleted, replaced or moved to another tenant is not returned.

## The graph applies the same filter at every step

A relation belongs to one chunk and carries its metadata, and `$graphLookup` gets the full filter in `restrictSearchWithMatch`. A walk cannot pass through a relation you may not see. A name you may not see looks like a name that does not exist.

## Choices that came from measurements

- **Hybrid leans on vectors, 0.9 to 0.1.** With `voyage-4-large`, giving words more weight than that was worse on every set we tried. See the [numbers](../README.md#measured).
- **Reranking is off by default.** In our tests `rerank-3` helped on one public dataset and hurt on another.
- **`$scoreFusion` weights are written as an expression.** On MongoDB 9.0.9, `combination.weights` had no effect in our tests with `minMaxScaler`.

The NFCorpus runs among these measurements counted both of its relevance grades as 1. They have not been repeated.

The decisions are in [docs/adr](adr/README.md).
