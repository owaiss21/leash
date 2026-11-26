# Architecture

Orbit Notes has three parts:

1. **Importer** reads markdown files from a configured folder and normalises headings.
2. **Indexer** tokenises the text and stores an inverted index in SQLite.
3. **Query API** answers keyword queries and returns ranked snippets.

Data flows importer -> indexer -> query API. The importer runs every 10 minutes.
The index is rebuilt from scratch nightly at 02:00 UTC. Typical index size is 40 MB
for 10k notes. The query API p95 latency target is 120 ms.
