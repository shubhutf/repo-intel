from repo_intel.bm25 import BM25, tokenize


def test_tokenize_splits_identifiers_and_keeps_the_whole_name():
    assert tokenize("FILE_UPLOAD_PERMISSIONS = None") == ["file", "upload", "permissions", "file_upload_permissions", "none"]
    assert tokenize("getUserByEmail") == ["get", "user", "email", "getuserbyemail"]  # "by" is a stopword
    assert tokenize("HTTPResponse") == ["http", "response", "httpresponse"]


def test_tokenize_drops_stopwords_digits_and_single_letters():
    assert tokenize("the value of x is 42") == ["value"]


def test_rare_exact_word_beats_common_words():
    docs = [
        tokenize("def save(self): return self.storage.save(name)"),
        tokenize("FILE_UPLOAD_PERMISSIONS = None"),
        tokenize("def open(self): return self.storage.open(name)"),
    ]
    scores = BM25(docs).scores(tokenize("uploaded files get FILE_UPLOAD_PERMISSIONS wrong, storage save"))
    assert scores.argmax() == 1  # the rare setting name outweighs the common "storage"/"save"


def test_chunk_without_query_words_scores_zero():
    scores = BM25([tokenize("connect to database"), tokenize("parse json")]).scores(tokenize("database timeout"))
    assert scores[0] > 0 and scores[1] == 0
