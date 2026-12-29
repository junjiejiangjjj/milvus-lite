"""Collection-level compaction integration tests + crash safety + long run.

These tests run compaction through the full Collection write path
(insert → flush → compaction → segment cache refresh) and verify both
correctness and resource boundedness.
"""

import os

import pytest

from milvus_lite.constants import (
    COMPACTION_MIN_FILES_PER_BUCKET,
    DEFAULT_PARTITION,
    MAX_DATA_FILES,
)
from milvus_lite.engine.collection import Collection
from milvus_lite.schema.types import CollectionSchema, DataType, FieldSchema


@pytest.fixture
def schema():
    return CollectionSchema(fields=[
        FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True),
        FieldSchema(name="vec", dtype=DataType.FLOAT_VECTOR, dim=2),
        FieldSchema(name="title", dtype=DataType.VARCHAR, nullable=True),
    ])


def _rec(i, prefix="doc"):
    return {
        "id": f"{prefix}_{i:05d}",
        "vec": [0.5, 0.25],
        "title": f"t{i}",
    }


# ---------------------------------------------------------------------------
# Compaction triggers from a sequence of flushes
# ---------------------------------------------------------------------------

def test_repeated_flush_triggers_compaction(tmp_path, schema, monkeypatch):
    """N small flushes accumulate N data files; once N hits MIN_FILES_PER_BUCKET,
    compaction merges them into one."""
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 100)

    col = Collection("c", str(tmp_path / "d"), schema)
    # Each insert(2) triggers a flush. After COMPACTION_MIN_FILES_PER_BUCKET
    # flushes (4), compaction kicks in.
    for i in range(0, 2 * COMPACTION_MIN_FILES_PER_BUCKET, 2):
        col.insert([_rec(i), _rec(i + 1)])

    # Compaction runs on the background worker — wait for it to drain.
    col._wait_for_bg()

    files = col._manifest.get_data_files(DEFAULT_PARTITION)
    # After compaction, the 4 small files should have been merged.
    assert len(files) == 1, f"expected 1 merged file, got {len(files)}: {files}"

    # All records still readable.
    for i in range(2 * COMPACTION_MIN_FILES_PER_BUCKET):
        rec = col.get([f"doc_{i:05d}"])
        assert len(rec) == 1, f"missing doc_{i:05d}"
    col.close()


def test_compaction_preserves_search_results(tmp_path, schema, monkeypatch):
    """Search must return the same results before and after compaction."""
    import numpy as np
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 150)

    col = Collection("c", str(tmp_path / "d"), schema)
    rng = np.random.default_rng(99)
    n = 30
    vectors = rng.standard_normal((n, 2)).astype(np.float32)
    records = [
        {"id": f"doc_{i:05d}", "vec": vectors[i].tolist(), "title": f"t{i}"}
        for i in range(n)
    ]
    col.insert(records)

    # By now, multiple flushes + compactions have happened. Verify a
    # query returns the brute-force expected top-5.
    q = vectors[0].tolist()
    results = col.search([q], top_k=5, metric_type="L2")
    [hits] = results
    actual = [h["id"] for h in hits]

    dists = np.linalg.norm(vectors - vectors[0], axis=1)
    expected = [f"doc_{i:05d}" for i in np.argsort(dists)[:5]]
    assert actual == expected
    col.close()


def test_compaction_after_delete_drops_deleted_rows(tmp_path, schema, monkeypatch):
    """Insert + flush, delete + flush, insert + flush + ... eventually
    compaction merges everything and the merged file should NOT contain
    the deleted pks."""
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 100)

    col = Collection("c", str(tmp_path / "d"), schema)
    # Round 1: insert 4 records, force flushes — they end up in segments.
    col.insert([_rec(0), _rec(1)])
    col.insert([_rec(2), _rec(3)])
    # Force-trigger compaction by adding 2 more flushes.
    col.delete(["doc_00000"])
    col.insert([_rec(4)])
    col.flush()
    col.delete(["doc_00001"])
    col.insert([_rec(5)])
    col.flush()  # four data files now permit compaction
    col._wait_for_bg()

    # After compaction, doc_00000 and doc_00001 should be gone.
    # doc_00002..00005 should still be readable.
    assert col.get(["doc_00000"]) == []
    assert col.get(["doc_00001"]) == []
    for i in range(2, 6):
        assert len(col.get([f"doc_{i:05d}"])) == 1
    col.close()


# ---------------------------------------------------------------------------
# Compaction crash injection
# ---------------------------------------------------------------------------

def test_crash_during_compaction_manifest_save(tmp_path, schema, monkeypatch):
    """Crash inside the compaction's Manifest.save(). The new merged file
    becomes an orphan; recovery cleans it up. Old files are still in the
    manifest and on disk, so all records remain queryable."""
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 100)

    data_dir = str(tmp_path / "d")
    col = Collection("c", data_dir, schema)
    # Build up COMPACTION_MIN_FILES_PER_BUCKET - 1 files cleanly so the
    # next flush triggers compaction.
    for i in range(0, 2 * (COMPACTION_MIN_FILES_PER_BUCKET - 1), 2):
        col.insert([_rec(i), _rec(i + 1)])

    # Now patch Manifest.save to raise on the NEXT call.
    from milvus_lite.storage import manifest as manifest_mod
    real_save = manifest_mod.Manifest.save
    saves_remaining = [1]  # let one save (the flush's save) succeed,
                            # then crash on compaction's save

    def crashing_save(self):
        if saves_remaining[0] > 0:
            saves_remaining[0] -= 1
            return real_save(self)
        raise SystemExit("crash during compaction manifest save")

    monkeypatch.setattr(manifest_mod.Manifest, "save", crashing_save)

    # This insert triggers a flush (1 save) + compaction (raises on 2nd save).
    # Compaction runs in bg, so the SystemExit surfaces when we drain.
    col.insert([_rec(100), _rec(101)])
    # Wait for bg — the crashing save logs via exception handler in
    # _bg_compact_and_index (doesn't re-raise to the main thread, but
    # manifest.save failure does leave the new merged parquet as orphan).
    col._wait_for_bg()

    # Restore save for shutdown path.
    monkeypatch.setattr(manifest_mod.Manifest, "save", real_save)
    del col

    # Restart — recovery should clean up any orphan compaction file
    # and leave the system in a consistent state.
    col2 = Collection("c", data_dir, schema)
    # All originally-inserted records must still be readable.
    n_committed = 2 * (COMPACTION_MIN_FILES_PER_BUCKET - 1)
    for i in range(n_committed):
        rec = col2.get([f"doc_{i:05d}"])
        assert len(rec) == 1, f"committed doc_{i:05d} missing after recovery"
    col2.close()


# ---------------------------------------------------------------------------
# Long-run resource boundedness
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_long_run_file_count_bounded(tmp_path, schema, monkeypatch):
    """Insert a lot of records with frequent flushes. Compaction must
    keep the data file count bounded."""
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 250)

    col = Collection("c", str(tmp_path / "d"), schema)
    n_records = 500
    max_files_seen = 0
    for i in range(n_records):
        col.insert([_rec(i)])
        files_now = len(col._manifest.get_data_files(DEFAULT_PARTITION))
        if files_now > max_files_seen:
            max_files_seen = files_now

    # The data file count should never grow unboundedly. With size-tiered
    # compaction at MIN_FILES_PER_BUCKET=4, the steady state is bounded by
    # roughly the number of size buckets times the bucket capacity.
    assert max_files_seen <= MAX_DATA_FILES, (
        f"data file count grew to {max_files_seen}, exceeds MAX_DATA_FILES={MAX_DATA_FILES}"
    )

    # Final state: every record should still be queryable.
    for i in range(0, n_records, 50):
        assert len(col.get([f"doc_{i:05d}"])) == 1
    col.close()


@pytest.mark.slow
def test_long_run_with_deletes_bounds_delta_index(tmp_path, schema, monkeypatch):
    """Insert many records, delete a fraction. delta_index size should
    never EXCEED the number of distinct deleted pks (it's an upper bound).

    Note: tombstone GC in Phase 6 is conservative — it uses the global
    min_active_data_seq, which means a tombstone is only reclaimed when
    NO live data row has seq ≤ delete_seq. With an interleaved pattern
    like "insert + delete immediately", the surviving 2/3 of the records
    keep the global min_active low forever, so almost no GC happens.
    Aggressive per-pk GC is a Phase 6+ optimization.
    """
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 250)

    col = Collection("c", str(tmp_path / "d"), schema)
    n_records = 200
    max_delta_index = 0
    deleted_pks: set = set()
    for i in range(n_records):
        col.insert([_rec(i)])
        if i % 3 == 0:
            pk = f"doc_{i:05d}"
            col.delete([pk])
            deleted_pks.add(pk)
        cur = len(col._delta_index)
        if cur > max_delta_index:
            max_delta_index = cur

    # Bounded by the number of distinct deleted pks.
    assert max_delta_index <= len(deleted_pks), (
        f"delta_index grew to {max_delta_index} > {len(deleted_pks)} distinct deletes"
    )
    # The deletes themselves must remain effective.
    for pk in deleted_pks:
        assert col.get([pk]) == [], f"deleted {pk} resurrected"
    col.close()


@pytest.mark.slow
def test_gc_progress_when_old_data_compacted_out(tmp_path, schema, monkeypatch):
    """A workload that DOES let GC make progress: delete the same pks
    repeatedly so the surviving content seq advances past old delete seqs.

    Concretely: insert N records, delete a fraction, then re-insert
    them all so their seqs all advance, then delete some again. After
    enough churn the early tombstones become unreachable.
    """
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 250)

    col = Collection("c", str(tmp_path / "d"), schema)
    # Round 1: insert 20 records, delete first 10 (their seqs are ~1..30).
    col.insert([_rec(i) for i in range(20)])
    col.delete([f"doc_{i:05d}" for i in range(10)])

    initial_delta_size = len(col._delta_index)

    # Round 2-N: re-insert ALL 20 records repeatedly, each cycle bumps
    # their seqs higher. Compaction merges files; the merged content
    # seq_min advances. Eventually tombstones with delete_seq below
    # the new min become GC-able.
    for cycle in range(20):
        col.insert([_rec(i) for i in range(20)])

    # The delta_index should have shrunk — at minimum, the very first
    # tombstones (with the smallest delete seqs) should be GC'd.
    final_delta = len(col._delta_index)
    assert final_delta < initial_delta_size, (
        f"GC made no progress: {initial_delta_size} → {final_delta}"
    )
    col.close()


@pytest.mark.slow
def test_long_run_search_consistency(tmp_path, schema, monkeypatch):
    """After many flushes + compactions, search results must still
    match a brute-force computation against the live state."""
    import numpy as np
    monkeypatch.setattr("milvus_lite.engine.collection.MEMTABLE_MEMORY_LIMIT", 200)

    col = Collection("c", str(tmp_path / "d"), schema)
    rng = np.random.default_rng(2026)
    n = 200
    vectors = rng.standard_normal((n, 2)).astype(np.float32)
    records = [
        {"id": f"doc_{i:05d}", "vec": vectors[i].tolist(), "title": f"t{i}"}
        for i in range(n)
    ]
    col.insert(records)

    # Delete a third of them.
    deleted_idx = list(range(0, n, 3))
    col.delete([f"doc_{i:05d}" for i in deleted_idx])

    # Compute the live set
    live_idx = [i for i in range(n) if i not in set(deleted_idx)]
    live_vectors = vectors[live_idx]

    # Random query.
    q = rng.standard_normal((1, 2)).astype(np.float32)
    results = col.search(q.tolist(), top_k=10, metric_type="L2")
    [hits] = results
    actual_ids = [h["id"] for h in hits]

    dists = np.linalg.norm(live_vectors - q[0], axis=1)
    expected_top = np.argsort(dists)[:10]
    expected_ids = [f"doc_{live_idx[i]:05d}" for i in expected_top]
    assert actual_ids == expected_ids
    col.close()


def test_delete_reclamation_threshold_and_insert_only_flush(tmp_path, schema, monkeypatch):
    import pyarrow.parquet as pq

    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.insert([_rec(i) for i in range(8)])
        col.flush()
        col._wait_for_bg()
        old = next(iter(col._segment_cache.values())).file_path
        col.delete([_rec(1)["id"]])
        col.flush()
        col._wait_for_bg()
        assert pq.ParquetFile(old).metadata.num_rows == 8

        calls = []
        original = col._compaction_mgr.surviving_rows

        def track(segment, deletes, *, force):
            calls.append(segment.file_path)
            return original(segment, deletes, force=force)

        monkeypatch.setattr(col._compaction_mgr, "surviving_rows", track)
        col.insert([_rec(8)])
        col.flush()
        col._wait_for_bg()
        assert not calls

        # The previous flush retained 1/8 deleted rows. A second distinct
        # delete reaches 25% at the next flush.
        col.delete([_rec(2)["id"]])
        col.flush()
        col._wait_for_bg()
        assert old in calls
        assert not os.path.exists(old)
        assert sorted(seg.num_rows for seg in col._segment_cache.values()) == [1, 6]
        assert sum(pq.ParquetFile(seg.file_path).metadata.num_rows
                   for seg in col._segment_cache.values()) == 7
    finally:
        col.close()


def test_compact_preserves_newer_pk_and_reopens(tmp_path, schema):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    try:
        col.insert([_rec(i) for i in range(10)])
        col.flush()
        col.delete([_rec(2)["id"]])
        col.flush()
        col.insert([dict(_rec(2), title="new")])
        col.compact()
        assert sum(seg.num_rows for seg in col._segment_cache.values()) == 10
    finally:
        col.close()
    reopened = Collection("c", path, schema)
    try:
        assert reopened.get([_rec(2)["id"]])[0]["title"] == "new"
        assert reopened.num_entities == 10
    finally:
        reopened.close()


@pytest.mark.parametrize("reopen", [True, False])
def test_drop_deleted_segment_before_delta_gc_failure(tmp_path, schema, monkeypatch, reopen):
    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.insert([_rec(0)])
        col.flush()
        col._wait_for_bg()
        old = next(iter(col._segment_cache.values())).file_path
        col.delete([_rec(0)["id"]])

        save = col._manifest.save

        def fail_gc_commit():
            if not col._manifest.get_delta_files(DEFAULT_PARTITION):
                raise OSError("delta cleanup failed")
            save()

        def unexpected_io(*args, **kwargs):
            pytest.fail("fully deleted segments need no parquet read or rewrite")

        with monkeypatch.context() as patch:
            patch.setattr(col._manifest, "save", fail_gc_commit)
            patch.setattr("milvus_lite.engine.compaction.read_data_file", unexpected_io)
            patch.setattr("milvus_lite.engine.compaction.write_data_file", unexpected_io)
            with pytest.raises(OSError, match="delta cleanup failed"):
                col.compact()
        assert not os.path.exists(old)
        assert not col._segment_cache
        assert col.get([_rec(0)["id"]]) == []
        [delta] = col._manifest.get_delta_files(DEFAULT_PARTITION)
        if reopen:
            col.close()
            col = Collection("c", str(tmp_path / "d"), schema)
        else:
            col.insert([_rec(1)])
            col.flush()
        col._wait_for_bg()
        assert col.num_entities == (0 if reopen else 1)
        assert not os.path.exists(os.path.join(col.data_dir, "partitions", DEFAULT_PARTITION, delta))
        assert not len(col._delta_index)
        assert not col._manifest.get_delta_files(DEFAULT_PARTITION)
    finally:
        col.close()


def test_reopen_reclaims_full_and_partial_segments(tmp_path, schema, monkeypatch):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    col.create_partition("other")
    col.insert([_rec(i) for i in range(4)])
    col.insert([_rec(5)], partition_name="other")
    col.flush()
    col._wait_for_bg()
    monkeypatch.setattr(col, "_schedule_bg_maintenance", lambda: None)
    col.delete([_rec(0)["id"], _rec(5)["id"]])
    col.close()

    reopened = Collection("c", path, schema)
    try:
        reopened._wait_for_bg()
        assert reopened._manifest.get_data_files("other") == []
        [segment] = reopened._segment_cache.values()
        assert segment.num_rows == 3
        assert reopened.num_entities == 3
    finally:
        reopened.close()


def test_failed_reclaim_commit_can_retry(tmp_path, schema, monkeypatch):
    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.insert([_rec(i) for i in range(8)])
        col.flush()
        col.delete([_rec(1)["id"]])
        col.flush()
        col._wait_for_bg()
        old = col._manifest.get_data_files(DEFAULT_PARTITION)

        def fail_save():
            raise OSError("manifest save failed")

        with monkeypatch.context() as patch:
            patch.setattr(col._manifest, "save", fail_save)
            with pytest.raises(OSError, match="manifest save failed"):
                col.compact()
        assert col._manifest.get_data_files(DEFAULT_PARTITION) == old
        assert col.get([_rec(1)["id"]]) == []
        col.compact()
        [segment] = col._segment_cache.values()
        assert segment.num_rows == 7
    finally:
        col.close()


def test_concurrent_flush_during_delete_planning(tmp_path, schema, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    col = Collection("c", str(tmp_path / "d"), schema)
    started, resume = Event(), Event()
    try:
        col.insert([_rec(i) for i in range(8)])
        col.flush()
        col._wait_for_bg()
        original = col._compaction_mgr.surviving_rows

        def pause(segment, deletes, *, force):
            started.set()
            resume.wait()
            return original(segment, deletes, force=force)

        monkeypatch.setattr(col._compaction_mgr, "surviving_rows", pause)
        col.delete([_rec(0)["id"], _rec(1)["id"]])
        col.flush()
        assert started.wait(5)

        def read_and_delete():
            assert not col.get([_rec(0)["id"]])
            col.delete([_rec(2)["id"], _rec(3)["id"]])
            col.flush()

        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                pool.submit(read_and_delete).result(timeout=5)
            finally:
                resume.set()
        col._wait_for_bg()
        [segment] = col._segment_cache.values()
        assert segment.pks == [_rec(i)["id"] for i in range(4, 8)]
    finally:
        resume.set()
        col.close()


def test_compact_rebuilds_loaded_indexes(tmp_path, schema):
    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.create_index("vec", {"index_type": "BRUTE_FORCE", "metric_type": "L2"})
        col.create_index("title", {"index_type": "INVERTED"})
        col.insert([_rec(i) for i in range(8)])
        col.flush()
        col.delete([_rec(2)["id"]])
        col.compact()
        [segment] = col._segment_cache.values()
        assert "vec" in segment.indexes
        assert "title" in segment.scalar_indexes
        assert col.query("title == 't2'") == []
        assert col.query("title == 't3'")[0]["id"] == _rec(3)["id"]
    finally:
        col.close()


def test_reclaim_does_not_reuse_stale_index_after_gc_error(tmp_path, schema, monkeypatch):
    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.create_index("title", {"index_type": "INVERTED"})
        col.insert([_rec(i) for i in range(10)])
        col.flush()
        col._wait_for_bg()
        col.delete([_rec(2)["id"]])

        def fail_gc(*args):
            raise OSError("injected GC error")

        with monkeypatch.context() as patch:
            patch.setattr(col._compaction_mgr, "_gc_delta_files", fail_gc)
            with pytest.raises(OSError, match="injected GC error"):
                col.compact()
        # Both rewrites preserve the original min and max sequence numbers.
        col.delete([_rec(4)["id"]])
        col.compact()
        assert col.query("title == 't4'") == []
        assert col.query("title == 't5'")[0]["id"] == _rec(5)["id"]
    finally:
        col.close()


@pytest.mark.parametrize("manual", [False, True])
def test_reclaim_uses_only_target_partition_deletes(tmp_path, schema, manual):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    try:
        col.create_partition("p")
        col.insert([_rec(i) for i in range(4)])
        col.insert([_rec(4)], partition_name="p")
        col.flush()
        col._wait_for_bg()
        # Only key 4 belongs to p. The default file also has a legitimate
        # delete, so checking only for the existence of delta files is unsafe.
        col.delete([_rec(0)["id"], _rec(4)["id"]], partition_name="p")
        col.delete([_rec(1)["id"]], partition_name=DEFAULT_PARTITION)
        if manual:
            col.compact()
        else:
            col.flush()
            col._wait_for_bg()
        assert not col._manifest.get_data_files("p")
        col.drop_partition("p")
        col.compact()
        [seg] = col._segment_cache.values()
        assert seg.pks == [_rec(i)["id"] for i in (0, 2, 3)]
    finally:
        col.close()
    reopened = Collection("c", path, schema)
    try:
        assert reopened.get([_rec(0)["id"]]) == [_rec(0)]
    finally:
        reopened.close()


def test_size_merge_filters_older_version_in_another_partition(tmp_path, schema):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    try:
        col.create_partition("p")
        for i in range(COMPACTION_MIN_FILES_PER_BUCKET - 1):
            col.insert([_rec(i)])
            col.flush()
        col.insert([dict(_rec(0), title="new")], partition_name="p")
        col.flush()
        col._wait_for_bg()
        col.delete([_rec(0)["id"]], partition_name="p")
        col.insert([_rec(99)])  # Trigger the default partition's size merge.
        col.flush()
        col._wait_for_bg()
        assert len(col._manifest.get_data_files(DEFAULT_PARTITION)) == 1
        col.drop_partition("p")
    finally:
        col.close()

    reopened = Collection("c", path, schema)
    try:
        assert reopened.get([_rec(0)["id"]]) == []
    finally:
        reopened.close()


def test_insert_only_flush_skips_partition_delta_reads(tmp_path, schema, monkeypatch):
    import milvus_lite.storage.delta_index as delta_index

    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.create_partition("p")
        # One large file plus three small files cannot merge by size.
        col.insert([dict(_rec(0), title=os.urandom(600_000).hex())])
        col.delete(["missing"])
        col.flush()
        col._wait_for_bg()
        reads = []
        original = delta_index.read_delta_file

        def track(path):
            reads.append(path)
            return original(path)

        monkeypatch.setattr(delta_index, "read_delta_file", track)
        for i in range(1, COMPACTION_MIN_FILES_PER_BUCKET):
            col.insert([_rec(i)])
            col.flush()
            col._wait_for_bg()
        assert len(col._segment_cache) == COMPACTION_MIN_FILES_PER_BUCKET
        assert not reads
    finally:
        col.close()


def test_wrong_partition_delete_survives_rewrite_then_size_merge(tmp_path, schema):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    try:
        col.create_partition("p")
        for i in range(3):
            col.insert([_rec(i)])
            col.flush()
        # Removing the large row moves this file into the three small files' bucket.
        col.insert([dict(_rec(4), title=os.urandom(600_000).hex()), _rec(5)])
        col.flush()
        col._wait_for_bg()
        col.delete([_rec(0)["id"]], partition_name="p")
        col.delete([_rec(4)["id"]], partition_name=DEFAULT_PARTITION)
        col.flush()
        col._wait_for_bg()
        assert len(col._manifest.get_data_files(DEFAULT_PARTITION)) == 4
        col.insert([_rec(6)], partition_name="p")
        col.flush()
        col._wait_for_bg()
        assert len(col._manifest.get_data_files(DEFAULT_PARTITION)) == 1
        col.drop_partition("p")
    finally:
        col.close()
    reopened = Collection("c", path, schema)
    try:
        assert reopened.get([_rec(0)["id"], _rec(4)["id"]]) == [_rec(0)]
    finally:
        reopened.close()


@pytest.mark.parametrize("manual", [False, True])
def test_reclaim_keeps_cross_partition_delete_effective(tmp_path, schema, manual):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    key = _rec(0)["id"]
    try:
        col.create_partition("p")
        col.insert([_rec(i) for i in range(10)])
        col.flush()
        col.insert([dict(_rec(0), title="new")], partition_name="p")
        col.flush()
        col._wait_for_bg()
        col.delete([key], partition_name="p")
        col.flush()
        col._wait_for_bg()
        assert not col._manifest.get_data_files("p")
        if manual:
            col.compact()
        else:
            for i in range(10, 13):
                col.insert([_rec(i)])
                col.flush()
            col._wait_for_bg()
        assert all(key not in seg.pk_to_row for seg in col._segment_cache.values())
        col.drop_partition("p")
    finally:
        col.close()
    reopened = Collection("c", path, schema)
    try:
        assert reopened.get([key]) == []
    finally:
        reopened.close()


def test_unrelated_merge_skips_partition_delta_reads(tmp_path, schema):
    from unittest.mock import patch
    from milvus_lite.storage import delta_index

    col = Collection("c", str(tmp_path / "d"), schema)
    try:
        col.create_partition("p")
        col.insert([_rec(i) for i in range(10)])
        col.flush()
        col.delete([_rec(1)["id"]], partition_name=DEFAULT_PARTITION)
        col.flush()
        col._wait_for_bg()
        with patch.object(delta_index, "read_delta_file", wraps=delta_index.read_delta_file) as read:
            for i in range(COMPACTION_MIN_FILES_PER_BUCKET):
                col.insert([_rec(100 + i)], partition_name="p")
                col.flush()
            col._wait_for_bg()
            assert len(col._manifest.get_data_files("p")) == 1
            read.assert_not_called()
    finally:
        col.close()


def test_partial_retire_failure_refreshes_cache_before_retry(tmp_path, schema, monkeypatch):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    key = _rec(0)["id"]
    try:
        col.create_partition("p")
        for i in (1, 3):
            col.insert([_rec(0), _rec(i), _rec(i + 1)])
            col.flush()
            col._wait_for_bg()
        col.insert([_rec(0)], partition_name="p")
        col.flush()
        col._wait_for_bg()
        col.delete([key], partition_name="p")

        original_save = col._manifest.save
        calls = 0

        def fail_second_rewrite():
            nonlocal calls
            calls += 1
            # 1: flush delta, 2: first retire rewrite, 3: second retire rewrite.
            if calls == 3:
                raise OSError("second retire manifest save failed")
            original_save()

        with monkeypatch.context() as patch:
            patch.setattr(col._manifest, "save", fail_second_rewrite)
            with pytest.raises(OSError, match="second retire manifest save failed"):
                col.compact()

        col.compact()
        assert col.num_entities == 4
        assert sorted(r["id"] for r in col.query()) == [_rec(i)["id"] for i in range(1, 5)]
    finally:
        col.close()

    reopened = Collection("c", path, schema)
    try:
        assert reopened.num_entities == 4
        assert sorted(r["id"] for r in reopened.query()) == [_rec(i)["id"] for i in range(1, 5)]
    finally:
        reopened.close()


def test_partial_reclaim_failure_refreshes_cache_before_retry(tmp_path, schema, monkeypatch):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    try:
        col.insert([_rec(0), _rec(1), _rec(2)])
        col.flush()
        col._wait_for_bg()
        col.insert([_rec(3), _rec(4), _rec(5)])
        col.flush()
        col._wait_for_bg()
        col.delete([_rec(0)["id"], _rec(3)["id"]])

        original_save = col._manifest.save
        calls = 0

        def fail_second_segment():
            nonlocal calls
            calls += 1
            # 1: flush delta, 2: first segment rewrite, 3: second segment rewrite.
            if calls == 3:
                raise OSError("second segment manifest save failed")
            original_save()

        with monkeypatch.context() as patch:
            patch.setattr(col._manifest, "save", fail_second_segment)
            with pytest.raises(OSError, match="second segment manifest save failed"):
                col.compact()

        col.compact()
        assert col.num_entities == 4
        assert sorted(r["id"] for r in col.query()) == [_rec(i)["id"] for i in (1, 2, 4, 5)]
    finally:
        col.close()

    reopened = Collection("c", path, schema)
    try:
        assert reopened.num_entities == 4
        assert sorted(r["id"] for r in reopened.query()) == [_rec(i)["id"] for i in (1, 2, 4, 5)]
    finally:
        reopened.close()


@pytest.mark.parametrize("retire", [False, True], ids=["reclaim", "retire"])
def test_retry_after_manifest_directory_fsync_failure(tmp_path, schema, monkeypatch, retire):
    path = str(tmp_path / "d")
    col = Collection("c", path, schema)
    expected = [_rec(i)["id"] for i in range(1, 9 if retire else 5)]

    def fail_fsync(directory):
        raise OSError("manifest directory fsync failed")

    try:
        col.insert([_rec(i) for i in range(5)])
        col.flush()
        col._wait_for_bg()
        if retire:
            # Keep the owner below the background reclaim threshold so manual
            # compaction first retires its older copy in the default partition.
            col.create_partition("p")
            col.insert([_rec(i) for i in (0, 5, 6, 7, 8)], partition_name="p")
            col.flush()
            col._wait_for_bg()
        col.delete([_rec(0)["id"]], partition_name="p" if retire else None)
        col.flush()
        col._wait_for_bg()

        with monkeypatch.context() as patch:
            patch.setattr("milvus_lite.storage.manifest.fsync_directory", fail_fsync)
            with pytest.raises(OSError, match="manifest directory fsync failed"):
                col.compact()

        col.compact()
        assert col.num_entities == len(expected)
        assert sorted(r["id"] for r in col.query()) == expected
    finally:
        col.close()

    reopened = Collection("c", path, schema)
    try:
        assert reopened.num_entities == len(expected)
        assert sorted(r["id"] for r in reopened.query()) == expected
    finally:
        reopened.close()
