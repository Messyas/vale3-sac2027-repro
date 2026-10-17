# Data provenance and availability

The snapshot contains five Yahoo chart responses (`vale`, `ibovespa`, `usdbrl`, `bhp`, `rio`), one FRED iron-ore CSV, and 31 reduced annual CVM archives. The CVM extracts retain company code 4170, filing metadata and consolidated BPA, DRE and DFC_MI statements. No full CVM archive is bundled.

`data/MANIFEST.json` is preserved byte for byte from the source artifact. Its historical `data/raw/` keys map to `data/snapshot/` in this repository. Entries for original full archives establish upstream provenance; their files are not bundled. `validation.snapshot_integrity` verifies exact membership, bytes and hashes for the 37 bundled raw files. Historical retrieval times are not invented if absent from the original manifest.

The decision date is the last observed B3 trading session. The target is the adjusted close-to-close return to the following month-end session, recorded as `label_available_at`. Peer prices are aligned to the latest US close strictly before the B3 decision date. Filing availability is receipt date plus one calendar day; versions are selected from those available at the decision.

Trailing totals are year-to-date plus previous annual minus previous year-to-date. If a complete latest calculation is unavailable, the latest complete period is used and its age is recorded. All generated dataset CSVs use CRLF. The required monthly dataset SHA-256 is `ef088f8ff8c1556f1ab3b2c0f2832f87846ebe501e68e68f30950cff8e83ccf1`.

The dataset has 176 monthly rows, including 162 with complete accounting inputs. BHP/RIO are equity proxies. Yahoo prices are revised adjusted histories. Historical CVM version coverage is not certified. FRED is a current vintage with an assumed 60-day publication delay; it is excluded from the primary models.

URLs are preserved in the original manifest. Network access is not needed for reconstruction or validation. Live collection and reconstruction are implemented. `collect` writes only to `results/output/live/`; `rebuild-live` adds processed data, primary metrics and `DIFF.md`. Every download records its URL, UTC retrieval time, size and SHA-256. Requests have at most three attempts with growing waits and a timeout. Full CVM ZIPs are temporary; retained extracts preserve their provenance in the live manifest and sidecars.

The live collection starts at the configured December 2011 horizon. Three-month and lagged diagnostic features can therefore be missing in the earliest rows, unlike the longer historical frozen responses. These differences are reported explicitly. They do not remove any of the 162 common eligible primary months beginning in March 2013. FRED uses the same public CSV endpoint with explicit date bounds; it remains diagnostic only.
