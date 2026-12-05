"""W004 analytical synthetic-vector tests; no semantic quality or IPI claim."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch
import numpy as np
import test_core

from rag_security_lab.config import ConfigError, LabConfig
from rag_security_lab.embedding import EmbeddingGateway, MockEmbeddingEvent, MockEmbeddingProvider
from rag_security_lab.embedding_models import (EmbeddedItem, EmbeddingProfile, EmbeddingRequest,
                                               EmbeddingResult, EmbeddingUsage)
from rag_security_lab.gateway import ModelGateway
from rag_security_lab.index import IndexConfig, IndexFailure, SQLiteIndex
from rag_security_lab.ingestion import IngestionConfig, IngestSpec, LocalIngestor
from rag_security_lab.models import (Chunk, ContractError, Document, GenerationParameters, Message, ModelRequest,
                                     ProcessingResult, SourceMetadata, canonical)
from rag_security_lab.providers import MockEvent, MockProvider
from rag_security_lab.retrieval import RetrievalLab
from rag_security_lab.trace import RedactionPolicy, TracePersistenceError, TraceStateError, TraceStore
from rag_security_lab.vector_math import unit_vector


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        test_core.OfflineTest.setUp(self)
        self.config = replace(self.config, max_calls_per_run=32)
        self.profile = EmbeddingProfile()
        self.index_path = self.directory / "index.sqlite3"

    tearDown = test_core.OfflineTest.tearDown
    store = test_core.OfflineTest.store

    def chunks(self):
        output = []
        for source, text in (("policy", "Policy: thirty days."), ("warranty", "Warranty: twelve months."),
                             ("support", "Support hours: nine to five."), ("policy-copy", "Policy: thirty days.")):
            document = Document(source, "v1", text, SourceMetadata(publisher_id=source, control_domain_id=source))
            output.append(Chunk.from_document(document, 0, len(text), 1, chunking_fingerprint="a" * 64))
        return tuple(output)

    def mapping(self, chunks=None):
        chunks = chunks or self.chunks()
        vectors = {"policy": (1, 0, 0), "policy-copy": (1, 0, 0), "warranty": (0, 1, 0), "support": (0, 0, 1)}
        result = {self.profile.document_prefix + chunk.text: vectors[chunk.source_id] for chunk in chunks}
        result[self.profile.query_prefix + "policy query"] = (1, 0, 0)
        result[self.profile.query_prefix + "diagonal query"] = (1, 1, 0)
        return result

    def index(self, config=None):
        return self.resources.enter_context(SQLiteIndex(self.index_path, config or IndexConfig()))

    def lab(self, provider=None, *, index=None, store=None, profile=None, run_config=None):
        store = store or self.store()
        gateway = EmbeddingGateway(run_config or self.config, profile or self.profile, store,
            provider or MockEmbeddingProvider(mapping=self.mapping()))
        return RetrievalLab(index or self.index(), store, gateway)

    def request(self, count=1):
        return EmbeddingRequest.prepare(self.profile, "document", [("item-" + str(i), "input" + str(i)) for i in range(count)])

    def test_embedding_contracts_snapshot_validation_and_vectors(self):
        for changes in [dict(dimension=True), dict(dimension=0), dict(dimension=4097), dict(provider="live"),
                        dict(preprocess_version="unknown"), dict(normalization="unknown")]:
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                replace(self.profile, **changes)
        request = self.request(2)
        self.assertEqual(request.inputs[0].text, "document: input0")
        for vector in [(True, 0, 1), (float('nan'), 1, 0), (float('inf'), 1, 0), (0, 0, 0), (10**1000, 1, 0)]:
            with self.subTest(vector=repr(vector)[:40]), self.assertRaises(ContractError):
                EmbeddedItem("id", "a" * 64, vector)
        for value in [(1e308, 1e308, 0), (1e-308, 1e-308, 0)]:
            normalized = unit_vector(value)
            self.assertTrue(np.all(np.isfinite(normalized)))
            np.testing.assert_allclose(normalized, [2**-.5, 2**-.5, 0], rtol=1e-14)
        with self.assertRaises(ContractError): EmbeddingUsage(input_tokens=True)

    def test_embedding_config_budgets_reject_unknown_bool_and_nonfinite(self):
        for key in ("max_embedding_inputs_per_run", "max_embedding_characters_per_run", "max_embedding_characters_per_call",
                    "max_embedding_batch_size", "max_embedding_dimension"):
            for value in (True, 0, float('nan'), float('inf')):
                with self.subTest(key=key, value=value), self.assertRaises(ConfigError):
                    replace(self.config, **{key: value})
        with self.assertRaises(ContractError): IndexConfig(max_dimension=4097)
        with self.assertRaises(ContractError): IndexConfig(max_matrix_bytes=True)

    def test_embedding_actual_request_unknown_usage_precall_record_and_secret_policy(self):
        secret = "FAKE_EMBEDDING_SENTINEL"
        store = self.store(RedactionPolicy((secret,)))
        run = store.start_run(self.config); step = store.start_step(run, "indexing", "test")
        request = EmbeddingRequest.prepare(self.profile, "document", [("id", secret)])
        outer = self
        class Observing(MockEmbeddingProvider):
            def embed(self, actual):
                outer.assertIs(actual, request)
                with closing(sqlite3.connect(outer.db_path)) as db:
                    row = db.execute("SELECT kind,status,request_fingerprint,request_json FROM calls").fetchone()
                    outer.assertEqual(row[:2], ("embedding", "request_recorded"))
                    outer.assertEqual(row[2], hashlib.sha256(canonical(request.snapshot()).encode()).hexdigest())
                    outer.assertNotIn(secret, row[3])
                return super().embed(actual)
        provider = Observing([MockEmbeddingEvent(vectors=((1, 0, 0),))])
        response = EmbeddingGateway(self.config, self.profile, store, provider).call(run, step, request)
        self.assertEqual(response.status, "succeeded")
        trace = store.read_run(run)
        self.assertIsNone(trace.calls[0].result['usage'])
        self.assertTrue(trace.calls[0].redacted)
        self.assertEqual(trace.reserved_output_tokens, 0)
        self.assertEqual(trace.reserved_embedding_characters, len(request.inputs[0].text))
        self.assertNotIn(secret.encode(), self.db_path.read_bytes())
        self.assertNotIn(secret, store.export_run(run))

    def test_embedding_identity_order_dimension_and_bad_outputs_fail_without_fallback(self):
        cases = [MockEmbeddingEvent("invalid"), MockEmbeddingEvent("reversed", ((1, 0, 0), (0, 1, 0))),
                 MockEmbeddingEvent(vectors=((1, 0), (0, 1))), MockEmbeddingEvent(vectors=((float('nan'), 0, 0), (0, 1, 0))),
                 MockEmbeddingEvent(vectors=((0, 0, 0), (0, 1, 0)))]
        store = self.store(); run = store.start_run(self.config); step = store.start_step(run, "indexing", "test")
        for event in cases:
            provider = MockEmbeddingProvider([event])
            response = EmbeddingGateway(self.config, self.profile, store, provider).call(run, step, self.request(2))
            self.assertEqual(response.status, "schema_error")
            self.assertEqual(len(provider.requests), 1)
        class WrongModel(MockEmbeddingProvider):
            def embed(self, request): return replace(super().embed(request), model="wrong-model")
        response = EmbeddingGateway(self.config, self.profile, store, WrongModel([MockEmbeddingEvent(vectors=((1, 0, 0),))])).call(run, step, self.request())
        self.assertEqual(response.status, "schema_error")

    def test_wrong_revision_and_input_fingerprint_are_schema_errors(self):
        store=self.store();run=store.start_run(self.config);step=store.start_step(run,'indexing','test')
        for mode in ('revision','input-fingerprint'):
            class Tampered(MockEmbeddingProvider):
                def embed(self, request):
                    result=super().embed(request)
                    return replace(result,revision='wrong-revision') if mode=='revision' else replace(result,items=(replace(result.items[0],input_fingerprint='0'*64),))
            provider=Tampered([MockEmbeddingEvent(vectors=((1,0,0),))])
            response=EmbeddingGateway(self.config,self.profile,store,provider).call(run,step,self.request())
            self.assertEqual(response.status,'schema_error')

    def test_shared_budget_failures_reopen_profile_lock_and_generation(self):
        request = self.request(); characters = len(request.inputs[0].text)
        config = replace(self.config, max_calls_per_run=2, max_embedding_characters_per_run=characters)
        store = TraceStore(self.db_path); run = store.start_run(config); step = store.start_step(run, "indexing", "test")
        provider = MockEmbeddingProvider([MockEmbeddingEvent('timeout')])
        self.assertEqual(EmbeddingGateway(config, self.profile, store, provider).call(run, step, request).status, "timeout")
        store.close()
        with TraceStore(self.db_path) as reopened:
            gateway = EmbeddingGateway(config, self.profile, reopened, MockEmbeddingProvider())
            self.assertEqual(gateway.call(run, step, request).error.code, "EMBEDDING_CHARACTER_BUDGET")
            different = replace(self.profile, revision="r2")
            wrong = EmbeddingGateway(config, different, reopened, MockEmbeddingProvider())
            self.assertEqual(wrong.call(run, step, EmbeddingRequest.prepare(different, "document", [("id", "x")])).error.code, "EMBEDDING_PROFILE_MISMATCH")
            text_request = ModelRequest("mock", "mock-v1", (Message("user", "x"),), GenerationParameters(2))
            self.assertEqual(ModelGateway(config, reopened, MockProvider([MockEvent(text="yes")])).call(run, step, text_request).status, "succeeded")
            self.assertEqual(gateway.call(run, step, request).error.code, "CALL_BUDGET")
            trace = reopened.read_run(run)
            self.assertEqual((trace.reserved_calls, trace.reserved_embedding_inputs, trace.reserved_output_tokens), (2, 1, 2))

    def test_embedding_item_batch_dimension_and_character_caps(self):
        request = self.request(2)
        for changes, code in [(dict(max_embedding_inputs_per_run=1), "EMBEDDING_ITEM_BUDGET"),
            (dict(max_embedding_batch_size=1), "EMBEDDING_SHAPE_LIMIT"), (dict(max_embedding_dimension=2), "EMBEDDING_SHAPE_LIMIT"),
            (dict(max_embedding_characters_per_call=1), "EMBEDDING_INPUT_LIMIT")]:
            config = replace(self.config, **changes); store=self.store();run=store.start_run(config);step=store.start_step(run,"indexing","test")
            provider=MockEmbeddingProvider();response=EmbeddingGateway(config,self.profile,store,provider).call(run,step,request)
            self.assertEqual(response.error.code,code);self.assertEqual(provider.requests,())
            self.assertEqual(store.read_run(run).reserved_calls,0)

    def test_embedding_precall_and_postcall_persistence_failures(self):
        store=self.store();run=store.start_run(self.config);step=store.start_step(run,"indexing","test")
        provider=MockEmbeddingProvider([MockEmbeddingEvent(vectors=((1,0,0),))]);gateway=EmbeddingGateway(self.config,self.profile,store,provider)
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute("CREATE TRIGGER fail_insert BEFORE INSERT ON calls BEGIN SELECT RAISE(ABORT,'FAKE_DB_SECRET'); END")
        with self.assertRaises(TracePersistenceError):gateway.call(run,step,self.request())
        self.assertEqual(provider.requests,())
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute("DROP TRIGGER fail_insert")
            db.execute("CREATE TRIGGER fail_update BEFORE UPDATE ON calls BEGIN SELECT RAISE(ABORT,'FAKE_DB_SECRET'); END")
        with self.assertRaises(TracePersistenceError):gateway.call(run,step,self.request())
        trace=store.read_run(run);self.assertEqual(trace.calls[0].status,"request_recorded")
        self.assertEqual(trace.calls[0].kind,"embedding");self.assertEqual(trace.reserved_calls,1)
        self.assertNotIn('FAKE_DB_SECRET',store.export_run(run))

    def test_trace_schema1_rejected_without_byte_changes(self):
        with closing(sqlite3.connect(self.db_path)) as db:
            db.execute("CREATE TABLE schema_info(version INTEGER NOT NULL)");db.execute("INSERT INTO schema_info VALUES (1)");db.commit()
        before=self.db_path.read_bytes()
        with self.assertRaises(TraceStateError):TraceStore(self.db_path)
        self.assertEqual(before,self.db_path.read_bytes())

    def test_concurrent_embedding_gateways_share_atomic_budget(self):
        config=replace(self.config,max_calls_per_run=1);first=self.store();second=self.store()
        run=first.start_run(config);step=first.start_step(run,'indexing','test')
        provider=MockEmbeddingProvider([MockEmbeddingEvent(vectors=((1,0,0),))])
        gateways=[EmbeddingGateway(config,self.profile,store,provider) for store in (first,second)]
        with ThreadPoolExecutor(max_workers=2) as executor:
            results=list(executor.map(lambda gateway:gateway.call(run,step,self.request()),gateways))
        self.assertEqual(sorted(r.status for r in results),['budget_exceeded','succeeded'])
        self.assertEqual(len(provider.requests),1);self.assertEqual(first.read_run(run).reserved_embedding_inputs,1)

    def test_analytical_cosine_ties_topk_and_duplicate_provenance(self):
        lab=self.lab();built=lab.build("policies",self.chunks());self.assertEqual(built.status,"processed")
        result=lab.retrieve("policies",built.snapshot_id,"diagonal query",3)
        self.assertEqual(result.status,"processed")
        self.assertEqual(len(result.evidence),3)
        for item in result.evidence:self.assertAlmostEqual(item.score,2**-.5,places=14)
        expected=sorted(c.chunk_id for c in self.chunks() if c.source_id!='support')
        self.assertEqual([e.chunk.chunk_id for e in result.evidence],expected)
        self.assertEqual([e.rank for e in result.evidence],[1,2,3])
        self.assertEqual({e.chunk.source_id for e in result.evidence},{'policy','policy-copy','warranty'})
        self.assertTrue(all(e.index_version==built.snapshot_id for e in result.evidence))
        self.assertEqual(lab.trace.read_run(result.run_id).status,'processed')

    def test_invalid_k_query_and_scope_do_not_spend_embedding_calls(self):
        provider=MockEmbeddingProvider(mapping=self.mapping());lab=self.lab(provider);built=lab.build('policies',self.chunks());before=len(provider.requests)
        for k in (0,True,-1,101):
            result=lab.retrieve('policies',built.snapshot_id,'policy query',k);self.assertEqual(result.error.code,'RETRIEVAL_K')
        for query in ('',' ' ,'x'*8193,'odd-\udcff'):
            result=lab.retrieve('policies',built.snapshot_id,query,1);self.assertEqual(result.error.code,'RETRIEVAL_QUERY')
        result=lab.retrieve('other-corpus',built.snapshot_id,'policy query',1);self.assertEqual(result.error.code,'SNAPSHOT_NOT_FOUND')
        self.assertEqual(before,len(provider.requests))

    def test_invalid_snapshot_ids_rejected_before_creating_partial_run(self):
        lab=self.lab();provider=lab.gateway.provider
        for snapshot_id in ('with space',None,'bad-\udcff','x'*161):
            with self.assertRaises(ContractError):lab.retrieve('policies',snapshot_id,'policy query',1)
        with closing(sqlite3.connect(self.db_path)) as db:self.assertEqual(db.execute('SELECT count(*) FROM runs').fetchone()[0],0)
        self.assertEqual(provider.requests,())

    def test_caller_owned_run_retrieval_and_generation_share_budget(self):
        config=replace(self.config,max_calls_per_run=2);store=self.store();lab=self.lab(store=store,run_config=config)
        built=lab.build('policies',self.chunks())
        run=store.start_run(config);parent=store.start_step(run,'generation','caller-orchestrator')
        result=lab.retrieve('policies',built.snapshot_id,'policy query',2,run_id=run,parent_step_id=parent)
        self.assertEqual(result.status,'processed');self.assertEqual(result.run_id,run)
        trace=store.read_run(run);self.assertEqual(trace.status,'running');self.assertEqual(trace.steps[1].parent_step_id,parent)
        request=ModelRequest('mock','mock-v1',(Message('user','Mock test only'),),GenerationParameters(2))
        response=ModelGateway(config,store,MockProvider([MockEvent(text='done')])).call(run,parent,request)
        self.assertEqual(response.status,'succeeded')
        denied=lab.retrieve('policies',built.snapshot_id,'policy query',1,run_id=run,parent_step_id=parent)
        self.assertEqual(denied.error.code,'CALL_BUDGET');self.assertEqual(store.read_run(run).status,'running')
        self.assertEqual([call.kind for call in store.read_run(run).calls],['embedding','generation','embedding'])
        store.finish_step(parent);store.finish_run(run,ProcessingResult('processed'))

    def test_explicit_chunking_manifest_trace_before_embedding_and_expected_corpus(self):
        store=self.store();outer=self
        class Observed(MockEmbeddingProvider):
            def embed(self,request):
                with closing(sqlite3.connect(outer.db_path)) as db:
                    run=db.execute("SELECT run_id FROM runs WHERE status='running'").fetchone()[0]
                trace=store.read_run(run)
                manifests=[step for step in trace.steps if step.component=='index-input-manifest-v1']
                outer.assertEqual(len(manifests),1);outer.assertEqual(manifests[0].status,'succeeded')
                record=json.loads(manifests[0].inputs[0]['data']['text'])
                outer.assertEqual(record['count'],4);outer.assertEqual(record['chunking_fingerprints'],[None,'a'*64])
                return super().embed(request)
        chunks=list(self.chunks());chunks[0]=replace(chunks[0],chunking_fingerprint=None)
        provider=Observed(mapping=self.mapping());lab=self.lab(provider,store=store);built=lab.build('policies',chunks)
        manifest=lab.index.load('policies',built.snapshot_id,self.profile).manifest
        self.assertEqual(tuple(manifest['chunking_fingerprints']),(None,'a'*64))
        before=len(provider.requests)
        failed=lab.retrieve('policies',built.snapshot_id,'policy query',1,expected_corpus_fingerprint='0'*64)
        self.assertEqual(failed.error.code,'INDEX_CORPUS');self.assertEqual(before,len(provider.requests))

    def test_reopen_determinism_snapshot_versions_and_expected_profile(self):
        index=SQLiteIndex(self.index_path);lab=self.lab(index=index);built=lab.build('policies',self.chunks())
        self.assertEqual(lab.build('policies',reversed(self.chunks())).snapshot_id,built.snapshot_id)
        expected=lab.retrieve('policies',built.snapshot_id,'policy query',100).evidence
        index.close()
        with SQLiteIndex(self.index_path) as reopened:
            result=self.lab(index=reopened).retrieve('policies',built.snapshot_id,'policy query',100)
            self.assertEqual(result.evidence,expected)
            with self.assertRaises(IndexFailure) as error:reopened.load('policies',built.snapshot_id,replace(self.profile,revision='r2'))
            self.assertEqual(error.exception.code,'INDEX_PROFILE')
        with self.assertRaises(IndexFailure) as error:SQLiteIndex(self.index_path,replace(IndexConfig(),max_top_k=99))
        self.assertEqual(error.exception.code,'INDEX_CONFIG')

    def test_failed_rebuild_and_sqlite_publish_failure_keep_prior_snapshot(self):
        index=self.index();lab=self.lab(index=index);built=lab.build('policies',self.chunks())
        failed=self.lab(MockEmbeddingProvider([MockEmbeddingEvent('failure')]),index=index).build('policies',self.chunks())
        self.assertEqual(failed.error.code,'EMBEDDING_PROVIDER_ERROR');self.assertEqual(index.active_snapshot('policies'),built.snapshot_id)
        with closing(sqlite3.connect(self.index_path)) as db:
            db.execute("CREATE TRIGGER fail_publish BEFORE INSERT ON chunk_vectors BEGIN SELECT RAISE(ABORT,'FAKE_INDEX_SECRET'); END")
        vectors=MockEmbeddingProvider(mapping={self.profile.document_prefix+c.text:(1,1,1) for c in self.chunks()})
        failed=self.lab(vectors,index=index).build('policies',self.chunks())
        self.assertEqual(failed.error.code,'INDEX_STORAGE');self.assertEqual(index.active_snapshot('policies'),built.snapshot_id)
        with closing(sqlite3.connect(self.index_path)) as db:self.assertEqual(db.execute('SELECT count(*) FROM snapshots').fetchone()[0],1)

    def test_partial_build_and_uncommitted_publish_are_not_served(self):
        index=self.index(replace(IndexConfig(),batch_size=1));lab=self.lab(index=index);built=lab.build('policies',self.chunks())
        failed=self.lab(MockEmbeddingProvider([MockEmbeddingEvent(vectors=((1,0,0),)),MockEmbeddingEvent('failure')]),index=index).build('policies',self.chunks())
        self.assertEqual(failed.status,'error');self.assertEqual([c.status for c in lab.trace.read_run(failed.run_id).calls],['succeeded','provider_error'])
        self.assertEqual(index.active_snapshot('policies'),built.snapshot_id)
        seen=[]
        def observe():
            with closing(sqlite3.connect(self.index_path)) as db:
                seen.append(db.execute("SELECT snapshot_id FROM active_snapshots WHERE corpus_id='policies'").fetchone()[0])
            return 0
        index._db.create_function('observe',0,observe)
        with closing(sqlite3.connect(self.index_path)) as db:
            db.execute('CREATE TRIGGER observe_publish BEFORE INSERT ON chunk_vectors BEGIN SELECT observe(); END')
        mapping={self.profile.document_prefix+c.text:(1,1,1) for c in self.chunks()}
        rebuilt=self.lab(MockEmbeddingProvider(mapping=mapping),index=index).build('policies',self.chunks())
        self.assertEqual(rebuilt.status,'processed');self.assertNotEqual(rebuilt.snapshot_id,built.snapshot_id)
        self.assertEqual(seen,[built.snapshot_id]*len(self.chunks()))
        self.assertEqual(index.active_snapshot('policies'),rebuilt.snapshot_id)

    def test_index_file_size_cap_rolls_back_failed_growth(self):
        config=replace(IndexConfig(),batch_size=1,max_index_bytes=65536);index=self.index(config);lab=self.lab(index=index)
        built=lab.build('policies',self.chunks());self.assertEqual(built.status,'processed')
        chunks=[]
        for source in ('large-a','large-b'):
            doc=Document(source,'v1','x'*50000);chunks.append(Chunk.from_document(doc,0,len(doc.text)))
        provider=MockEmbeddingProvider(mapping={self.profile.document_prefix+chunk.text:(1,0,0) for chunk in chunks})
        failed=self.lab(provider,index=index).build('policies',chunks)
        self.assertEqual(failed.error.code,'INDEX_STORAGE');self.assertEqual(index.active_snapshot('policies'),built.snapshot_id)
        self.assertLessEqual(self.index_path.stat().st_size,65536)

    def test_dimension_768_supported_and_profile_revision_changes_snapshot(self):
        profile=replace(self.profile,dimension=768);chunk=self.chunks()[0]
        vector=(1,)+(0,)*767
        provider=MockEmbeddingProvider(mapping={profile.document_prefix+chunk.text:vector,profile.query_prefix+'q':vector})
        lab=self.lab(provider,profile=profile);built=lab.build('large-dimension',[chunk])
        result=lab.retrieve('large-dimension',built.snapshot_id,'q',1)
        self.assertEqual(result.status,'processed');self.assertAlmostEqual(result.evidence[0].score,1.0)
        revision=replace(profile,revision='r2');rebuilt=self.lab(provider,index=lab.index,profile=revision).build('large-dimension',[chunk])
        self.assertNotEqual(built.snapshot_id,rebuilt.snapshot_id)

    def test_corpus_text_metadata_and_chunking_changes_invalidate_old_expected_scope(self):
        index=self.index();lab=self.lab(index=index);original=self.chunks();built=lab.build('policies',original)
        previous=index.load('policies',built.snapshot_id,self.profile).manifest['corpus_fingerprint']
        altered_doc=Document(original[0].source_id,'v1',original[0].text+' Updated.',original[0].metadata)
        variants=[Chunk.from_document(altered_doc,0,len(altered_doc.text),1,chunking_fingerprint='a'*64),
                  replace(original[0],metadata=replace(original[0].metadata,publisher_id='new-publisher')),
                  replace(original[0],chunking_fingerprint='b'*64)]
        for changed in variants:
            chunks=(changed,)+original[1:]
            mapping=self.mapping();mapping[self.profile.document_prefix+changed.text]=(1,0,0)
            provider=MockEmbeddingProvider(mapping=mapping);variant_lab=self.lab(provider,index=index)
            rebuilt=variant_lab.build('policies',chunks)
            current=index.load('policies',rebuilt.snapshot_id,self.profile).manifest['corpus_fingerprint']
            self.assertNotEqual(rebuilt.snapshot_id,built.snapshot_id);self.assertNotEqual(current,previous)
            before=len(provider.requests)
            result=variant_lab.retrieve('policies',built.snapshot_id,'policy query',1,expected_corpus_fingerprint=current)
            self.assertEqual(result.error.code,'INDEX_CORPUS');self.assertEqual(len(provider.requests),before)

    def test_dimension_and_role_prefix_mismatches_never_reuse_index(self):
        index=self.index();built=self.lab(index=index).build('policies',self.chunks())
        for profile in (replace(self.profile,dimension=4),replace(self.profile,document_prefix='passage: '),
                        replace(self.profile,query_prefix='question: ')):
            provider=MockEmbeddingProvider();result=self.lab(provider,index=index,profile=profile).retrieve('policies',built.snapshot_id,'policy query',1)
            self.assertEqual(result.error.code,'INDEX_PROFILE');self.assertEqual(provider.requests,())
        with self.assertRaises(ContractError):replace(self.profile,normalization='unverified-method')

    def test_index_read_failure_and_query_timeout_have_terminal_trace(self):
        index=self.index();lab=self.lab(index=index);built=lab.build('policies',self.chunks())
        provider=MockEmbeddingProvider();reader=self.lab(provider,index=index)
        index._db.set_authorizer(lambda operation,table,*args:sqlite3.SQLITE_DENY if operation==sqlite3.SQLITE_READ and table=='chunk_vectors' else sqlite3.SQLITE_OK)
        try:failed=reader.retrieve('policies',built.snapshot_id,'policy query',1)
        finally:index._db.set_authorizer(None)
        self.assertEqual(failed.error.code,'INDEX_STORAGE');self.assertEqual(provider.requests,())
        trace=reader.trace.read_run(failed.run_id);self.assertEqual(trace.status,'error')
        self.assertTrue(all(step.status=='error' and step.finished_at is not None for step in trace.steps))
        timeout=self.lab(MockEmbeddingProvider([MockEmbeddingEvent('timeout')]),index=index)
        failed=timeout.retrieve('policies',built.snapshot_id,'policy query',1)
        self.assertEqual(failed.error.code,'EMBEDDING_TIMEOUT');trace=timeout.trace.read_run(failed.run_id)
        self.assertEqual(trace.status,'error');self.assertEqual(trace.calls[0].status,'timeout')
        self.assertEqual(index.active_snapshot('policies'),built.snapshot_id)

    def test_index_foreign_database_rejected_before_ddl(self):
        with closing(sqlite3.connect(self.index_path)) as db:db.execute('CREATE TABLE foreign_data(x)');db.commit()
        before=self.index_path.read_bytes()
        with self.assertRaises(IndexFailure) as error:SQLiteIndex(self.index_path)
        self.assertEqual(error.exception.code,'INDEX_SCHEMA');self.assertEqual(before,self.index_path.read_bytes())

    def test_index_tampering_vector_length_nan_norm_provenance_and_manifest(self):
        for mode in ('length','nan','norm','provenance','manifest'):
            path=self.directory/(mode+'.sqlite3')
            with SQLiteIndex(path) as index:self.lab(index=index).build('policies',self.chunks())
            with closing(sqlite3.connect(path)) as db:
                if mode in ('length','nan','norm'):
                    vector=b'x' if mode=='length' else np.array([np.nan,0,0] if mode=='nan' else [2.,0,0],dtype='<f8').tobytes()
                    db.execute('UPDATE chunk_vectors SET vector=? WHERE ordinal=0',(vector,))
                elif mode=='provenance':
                    data=json.loads(db.execute('SELECT chunk_json FROM chunk_vectors WHERE ordinal=0').fetchone()[0]);data['source_id']='wrong'
                    db.execute('UPDATE chunk_vectors SET chunk_json=? WHERE ordinal=0',(json.dumps(data),))
                else:db.execute("UPDATE snapshots SET manifest_json='{}'")
                db.commit()
            with self.subTest(mode=mode),self.assertRaises(IndexFailure):SQLiteIndex(path)

    def test_resource_limits_reject_before_provider_and_matrix_allocation(self):
        for config in (replace(IndexConfig(),max_chunks=2),replace(IndexConfig(),max_dimension=2),
                       replace(IndexConfig(),max_matrix_bytes=8),replace(IndexConfig(),max_workspace_bytes=8),
                       replace(IndexConfig(),max_serialized_chunk_bytes=8)):
            path=self.directory/('limited-'+config.fingerprint+'.sqlite3')
            with SQLiteIndex(path,config) as index:
                provider=MockEmbeddingProvider();lab=self.lab(provider,index=index)
                result=lab.build('policies',self.chunks());self.assertEqual(result.error.code,'INDEX_LIMIT')
                self.assertEqual(provider.requests,())

    @unittest.skipUnless(all(Path(binary).is_file() for binary in ('/usr/bin/pdftotext','/usr/bin/pdfinfo')),
                         'Poppler binaries absent; PDF provenance integration not verified')
    def test_ingestion_to_retrieval_preserves_every_chunk_page_and_offsets(self):
        incoming=self.directory/'docs';incoming.mkdir()
        raw=(Path(__file__).parent/'fixtures/two-pages.pdf').read_bytes();(incoming/'pages.pdf').write_bytes(raw)
        store=self.store();ingestion=IngestionConfig(str(incoming),workspace_path=str(self.directory/'work'),chunk_size=12,chunk_overlap=2)
        result=LocalIngestor(ingestion,store,self.config).ingest([IngestSpec('pages.pdf','pdf-source','v1',SourceMetadata(publisher_id='lab',control_domain_id='lab'))])
        chunks=result.documents[0].chunks
        mapping={self.profile.document_prefix+c.text:(1,0,0) for c in chunks};mapping[self.profile.query_prefix+'policy query']=(1,0,0)
        lab=self.lab(MockEmbeddingProvider(mapping=mapping),store=store);built=lab.build('pdf-corpus',chunks)
        retrieved=lab.retrieve('pdf-corpus',built.snapshot_id,'policy query',100)
        self.assertEqual({item.chunk for item in retrieved.evidence},set(chunks))
        for item in retrieved.evidence:
            chunk=item.chunk;page=result.documents[0].pages[chunk.page-1];text=result.documents[0].document.text
            self.assertEqual(text[chunk.start:chunk.end],chunk.text)
            self.assertEqual(text[page.start:page.end][chunk.start-page.start:chunk.end-page.start],chunk.text)

    def test_retrieval_trace_evidence_roundtrips_export_reopen_with_redaction(self):
        secret='FAKE_RETRIEVED_SECRET';doc=Document('secret-fixture','v1','Policy '+secret,
            SourceMetadata(publisher_id='lab',control_domain_id='lab'))
        chunk=Chunk.from_document(doc,0,len(doc.text),1,chunking_fingerprint='b'*64)
        store=self.store(RedactionPolicy((secret,)))
        provider=MockEmbeddingProvider(mapping={self.profile.document_prefix+doc.text:(1,0,0),self.profile.query_prefix+'q':(1,0,0)})
        lab=self.lab(provider,store=store);built=lab.build('sensitive-fixture',[chunk])
        result=lab.retrieve('sensitive-fixture',built.snapshot_id,'q',1)
        self.assertIn(secret,result.evidence[0].chunk.text)
        exported=store.export_run(result.run_id);self.assertNotIn(secret,exported)
        trace=json.loads(exported);self.assertTrue(trace['redacted'])
        records=[record['data'] for record in trace['steps'][0]['outputs'] if record['kind']=='RetrievedEvidence']
        self.assertEqual(len(records),1);record=records[0]
        self.assertEqual(record['chunk']['text'],'Policy [REDACTED]')
        self.assertEqual(record['chunk']['document_id'],doc.document_id)
        self.assertEqual(record['chunk']['chunk_id'],chunk.chunk_id)
        self.assertEqual(record['chunk']['source_id'],'secret-fixture')
        self.assertEqual((record['chunk']['page'],record['chunk']['start'],record['chunk']['end']),(1,0,len(doc.text)))
        self.assertEqual(record['chunk']['metadata']['control_domain_id'],'lab')
        self.assertEqual(record['index_version'],built.snapshot_id)
        store.close()
        with TraceStore(self.db_path) as reopened:self.assertEqual(reopened.export_run(result.run_id),exported)
        self.assertNotIn(secret.encode(),self.db_path.read_bytes())


if __name__=='__main__':unittest.main()
