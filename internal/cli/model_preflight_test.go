// Copyright (c) 2026 OpenWALDO Project contributors
// Copyright (c) 2026 CtrlIQ, Inc.
// Copyright (c) 2026 Gregory M. Kurtzer
// SPDX-License-Identifier: Apache-2.0

package cli

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/openwaldo/waldo/internal/config"
	"github.com/openwaldo/waldo/internal/corpus"
	"github.com/openwaldo/waldo/internal/lookaside"
	"github.com/openwaldo/waldo/internal/record"
	"github.com/openwaldo/waldo/internal/shard"
	"github.com/parquet-go/parquet-go"
	"github.com/openwaldo/waldo/internal/training"
)

type preflightFixtureSource []training.Record

func (source preflightFixtureSource) Stream(ctx context.Context, consume func(training.Record) error) error {
	for _, record := range source {
		if err := ctx.Err(); err != nil {
			return err
		}
		if err := consume(record); err != nil {
			return err
		}
	}
	return nil
}

func TestMeasureComposeRecordSourceReportsFertilityLengthsAndFit(t *testing.T) {
	spec, codec, err := training.ResolveTokenizer("byte", training.ByteTokenizerRevision, 259)
	if err != nil {
		t.Fatal(err)
	}
	measurement, err := measureComposeRecordSource(context.Background(), preflightFixtureSource{
		{Text: "abc", Corpus: "alpha"},
		{Text: "é", Corpus: "alpha"},
		{Text: "12345", Corpus: "beta"},
	}, spec, codec, 4, 3, io.Discard, "fixture")
	if err != nil {
		t.Fatal(err)
	}
	if measurement.Records != 3 || measurement.UTF8Bytes != 10 || measurement.Tokens != 10 || measurement.Characters != 9 {
		t.Fatalf("measurement = %+v", measurement)
	}
	if measurement.BytesPerToken != 1 || measurement.RecordP50Tokens != 3 || measurement.RecordP90Tokens != 5 || measurement.RecordP95Tokens != 5 {
		t.Fatalf("measurement = %+v", measurement)
	}
	if measurement.FitOneSequencePercent < 66.6 || measurement.FitOneSequencePercent > 66.7 || len(measurement.Corpora) != 2 {
		t.Fatalf("measurement = %+v", measurement)
	}
}

func TestApplyCorpusExposureUsesDeclaredWeights(t *testing.T) {
	corpora := []composeCorpusFertility{
		{Corpus: "alpha", Records: 10, Tokens: 90},
		{Corpus: "beta", Records: 20, Tokens: 180},
	}
	applyCorpusExposure(corpora, training.ResolvedParameters{Data: training.DataPlan{
		Order: "corpus-weighted-shuffle-v1", CorpusWeights: map[string]uint64{"alpha": 1, "beta": 3},
	}}, 400)
	if corpora[0].PlannedTargets != 100 || corpora[0].EffectivePasses != 1 || corpora[1].PlannedTargets != 300 || corpora[1].EffectivePasses != 1.5 {
		t.Fatalf("corpora = %+v", corpora)
	}
}

func TestComposeEpochTargetsPreservesContinuousPackingBoundary(t *testing.T) {
	targets, err := composeEpochTargets(99, 3)
	if err != nil || targets != 299 {
		t.Fatalf("targets = %d, error = %v", targets, err)
	}
}

func TestWriteComposePreflightMakesScopeExplicit(t *testing.T) {
	report := composePreflightReport{Stages: []composeStagePreflight{{
		Name: "example", SequenceTokens: 512, EffectiveContextBytes: 2048,
		Training:              composeCorpusMeasurement{Records: 10, UTF8Bytes: 1000, Tokens: 250, BytesPerToken: 4, FitOneSequencePercent: 100},
		Evaluation:            composeCorpusMeasurement{Records: 2, BytesPerToken: 4.1},
		UniqueTrainingTargets: 259, PlannedTrainingTokens: 518, EffectiveCorpusPasses: 2,
	}}}
	var output bytes.Buffer
	writeComposePreflight(&output, report)
	for _, want := range []string{"TOKENIZER MEASUREMENT example", "4.000 bytes/token", "2.00 effective corpus passes", "not disjoint from tokenizer training"} {
		if !strings.Contains(output.String(), want) {
			t.Fatalf("output missing %q: %s", want, output.String())
		}
	}
}

func TestModelForecastPreflightMeasuresComposeWithoutTraining(t *testing.T) {
	seedMultiNodeCorpus(t)
	composePath := filepath.Join(t.TempDir(), "compose.yaml")
	compose := `kind: waldo-model-compose
schema: 1
architecture:
  family: decoder-transformer
  context_tokens: 64
  vocabulary_size: 259
  hidden_size: 64
  intermediate_size: 192
  layers: 2
  attention_heads: 4
  key_value_heads: 2
  tie_embeddings: true
  parameter_dtype: float32
  tokenizer:
    name: byte
    revision: builtin-byte-schema-1
stages:
  - name: pretrain
    type: pre-training
    objective: causal-language-modeling
    corpora:
      - books
    parameters:
      steps: 2
      batch_size: 1
      sequence_length: 64
      learning_rate: 0.001
      seed: 7
      evaluation_fraction: 0
`
	if err := os.WriteFile(composePath, []byte(compose), 0o644); err != nil {
		t.Fatal(err)
	}
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"--json", "model", "forecast", composePath, "--measure-tokenizer"}, &stdout, &stderr); code != 0 {
		t.Fatalf("code = %d, stderr = %q", code, stderr.String())
	}
	var output struct {
		TokenizerMeasurement composePreflightReport `json:"tokenizer_measurement"`
	}
	if err := json.Unmarshal(stdout.Bytes(), &output); err != nil {
		t.Fatal(err)
	}
	if len(output.TokenizerMeasurement.Stages) != 1 {
		t.Fatalf("tokenizer measurement = %+v", output.TokenizerMeasurement)
	}
	stage := output.TokenizerMeasurement.Stages[0]
	if stage.Training.Records != 1 || stage.Training.Tokens == 0 || stage.PlannedTrainingTokens != 128 || stage.EffectiveCorpusPasses <= 0 {
		t.Fatalf("stage = %+v", stage)
	}
}

func TestModelForecastRejectsAmbiguousPreflightName(t *testing.T) {
	var stdout, stderr bytes.Buffer
	if code := Run([]string{"model", "forecast", "--preflight"}, &stdout, &stderr); code == 0 {
		t.Fatal("deprecated --preflight unexpectedly succeeded")
	}
	for _, want := range []string{"--preflight was renamed", "--measure-tokenizer", "not a required training preflight"} {
		if !strings.Contains(stderr.String(), want) {
			t.Fatalf("stderr missing %q: %s", want, stderr.String())
		}
	}
}

func TestModelForecastPreflightCountsSharedShardPerCorpus(t *testing.T) {
	// Issue #116: two corpus manifests referencing the same shard with
	// different local filters must both reach the record partition. The
	// forecast preflight must count both views, not deduplicate the shard
	// into a single row set.
	root := t.TempDir()
	first := "record from alpha"
	second := "record from beta"
	var parquetData bytes.Buffer
	writer := parquet.NewGenericWriter[shard.Row](&parquetData)
	if _, err := writer.Write([]shard.Row{
		{SHA256: record.TextHash(first), Kind: record.KindPretrain, Text: first, Source: "left", License: "CC0-1.0", Tokens: 4},
		{SHA256: record.TextHash(second), Kind: record.KindPretrain, Text: second, Source: "right", License: "CC0-1.0", Tokens: 4},
	}); err != nil {
		t.Fatal(err)
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	content := parquetData.Bytes()
	digestArray := sha256.Sum256(content)
	digest := hex.EncodeToString(digestArray[:])
	source := filepath.Join(root, "source.parquet")
	if err := os.WriteFile(source, content, 0o644); err != nil {
		t.Fatal(err)
	}
	writeCLIFile(t, filepath.Join(root, "index.json"), `{
  "kind": "index", "schema": 1, "path": "",
  "entries": [{"name": "corpora", "type": "dir"}]
}`)
	for _, name := range []string{"alpha", "beta"} {
		writeCLIFile(t, filepath.Join(root, "corpora", name, "index.json"), fmt.Sprintf(`{
  "kind": "index", "schema": 1, "path": "corpora/%s",
  "entries": [{"name": "%s.json", "type": "manifest"}]
}`, name, name))
		writeCLIFile(t, filepath.Join(root, "corpora", name, name+".json"), fmt.Sprintf(`{
  "kind": "manifest", "schema": 1, "name": "%s", "title": "%s",
  "description": "Shared-shard fixture.", "license": "CC0-1.0",
  "sources": [{"name": "source", "source": "Fixture", "url": "https://example.test", "sha256": %q}],
  "converted_by": {"tool": "test", "version": "1", "profile": "text", "recipe": "test/v1", "tokenizer": "byte"},
  "shards": [{"url": %q, "sha256": %q, "sources": ["source"], "docs": 2, "tokens": 8, "bytes": %d}]
}`, name, strings.ToUpper(name), strings.Repeat("a", 64), source, digest, len(content)))
	}
	t.Setenv("WALDO_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	if err := config.Save(config.Config{Index: root, Lookaside: config.Lookaside{Scratch: filepath.Join(t.TempDir(), "scratch")}, Model: config.Model{Root: filepath.Join(t.TempDir(), "models"), Backend: "fake"}}); err != nil {
		t.Fatal(err)
	}
	targets, err := resolveIndexArgumentsWithWarning(context.Background(), []string{"corpora/alpha", "corpora/beta"}, io.Discard)
	if err != nil {
		t.Fatal(err)
	}
	policy, err := corpus.NewLicensePolicy(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	cache, err := lookaside.DefaultCache()
	if err != nil {
		t.Fatal(err)
	}
	bom, err := corpus.BuildBOM(context.Background(), targets, policy, cache)
	if err != nil {
		t.Fatal(err)
	}
	materialized, err := corpus.Materialize(context.Background(), bom, cache, nil)
	if err != nil {
		t.Fatal(err)
	}
	inputs := verifiedTrainingInputs(materialized, bom)
	if len(inputs) != 2 {
		t.Fatalf("verifiedTrainingInputs = %d inputs for one shared shard across two corpora, want 2: %+v", len(inputs), inputs)
	}
	groups := map[string]bool{}
	for _, input := range inputs {
		groups[input.Corpus] = true
	}
	if len(groups) != 2 {
		t.Fatalf("expected two corpus groups on one shared shard, got %v", groups)
	}
}
