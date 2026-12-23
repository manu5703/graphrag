import pytest

from retrieval import FilterError, LocalVectorStore, S3VectorsStore, cosine_distance, matches

META = {"status": "effective", "sites": ["Nordhavn", "Riverton"], "products": ["Gen1"], "doc_number": "SOP-1101", "version": "1"}


@pytest.mark.parametrize(
    "flt, expected",
    [
        (None, True),
        ({"status": "effective"}, True),
        ({"status": {"$eq": "retired"}}, False),
        ({"sites": {"$eq": "Riverton"}}, True),  # list field: any element
        ({"sites": {"$eq": "Lakeshore"}}, False),
        ({"sites": {"$in": ["Lakeshore", "Nordhavn"]}}, True),
        ({"sites": {"$nin": ["Nordhavn"]}}, False),
        ({"status": {"$ne": "draft"}}, True),
        ({"equipment": {"$exists": False}}, True),
        ({"equipment": {"$eq": "HSG-200"}}, False),  # missing key never matches
        ({"$and": [{"status": "effective"}, {"products": {"$eq": "Gen2"}}]}, False),
        ({"$or": [{"status": "retired"}, {"products": {"$eq": "Gen1"}}]}, True),
        ({"version": {"$gte": "1"}}, True),
    ],
)
def test_filter_semantics(flt, expected):
    assert matches(META, flt) is expected


def test_bad_filters_raise():
    with pytest.raises(FilterError):
        matches(META, {"$not": {"status": "draft"}})
    with pytest.raises(FilterError):
        matches(META, {"sites": {"$gt": "A"}})


def test_cosine_distance():
    assert cosine_distance([1, 0], [1, 0]) == pytest.approx(0.0)
    assert cosine_distance([1, 0], [0, 1]) == pytest.approx(1.0)
    assert cosine_distance([0, 0], [1, 0]) == 1.0


def test_local_store_filters_before_ranking(tmp_path):
    store = LocalVectorStore(tmp_path / "vs.json")
    store.put([
        {"key": "a", "data": {"float32": [1.0, 0.0]}, "metadata": {"status": "retired"}},
        {"key": "b", "data": {"float32": [0.9, 0.1]}, "metadata": {"status": "effective"}},
        {"key": "c", "data": {"float32": [0.0, 1.0]}, "metadata": {"status": "effective"}},
    ])
    hits = store.query([1.0, 0.0], top_k=2, filter={"status": "effective"})
    assert [h["key"] for h in hits] == ["b", "c"]  # the closest vector is filtered out, top_k still filled
    store.delete(["b"])
    assert [h["key"] for h in store.query([1.0, 0.0], top_k=5)] == ["a", "c"]


class FakeS3V:
    def __init__(self):
        self.calls = []

    def put_vectors(self, **kw):
        self.calls.append(("put", len(kw["vectors"])))

    def delete_vectors(self, **kw):
        self.calls.append(("delete", len(kw["keys"])))

    def query_vectors(self, **kw):
        self.calls.append(("query", kw))
        return {"vectors": [{"key": "a", "distance": 0.1, "metadata": {"status": "effective"}}]}


def test_s3vectors_store_batches_and_query_shape():
    fake = FakeS3V()
    store = S3VectorsStore(fake, "bucket", "idx")
    store.put([{"key": str(i)} for i in range(250)])
    store.delete([str(i) for i in range(3)])
    assert fake.calls == [("put", 100), ("put", 100), ("put", 50), ("delete", 3)]
    hits = store.query([0.1], top_k=3, filter={"status": "effective"})
    kw = fake.calls[-1][1]
    assert kw["vectorBucketName"] == "bucket" and kw["topK"] == 3 and kw["filter"] == {"status": "effective"}
    assert hits == [{"key": "a", "distance": 0.1, "metadata": {"status": "effective"}}]


def test_answer_prompt_per_corpus():
    from retrieval import ANSWER_SYSTEM, answer_system

    assert answer_system("synthetic") == ANSWER_SYSTEM  # unchanged for the synthetic eval
    real = answer_system("real")
    assert real.startswith("You answer questions about clinical trial protocols")
    assert "different trial or protocol version" in real and "SOP" not in real and "granulator" not in real
