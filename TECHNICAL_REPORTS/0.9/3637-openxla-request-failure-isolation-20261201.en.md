# Technical Report: PR #3637 - OpenXLA request failure isolation

**Date**: 2026-12-01
**Status**: Completed
**Languages**: Rust
**Risk Level**: Low

2026-12-01 · [PR #3637](https://github.com/lablup/mlxcel/pull/3637) · [Issue #3395](https://github.com/lablup/mlxcel/issues/3395)

## Summary

The OpenXLA batch engine can report a failure for an individual request. A failed prefill releases its slot for reuse, and the worker can continue serving other clients.

## Problem

A prefill or decode error previously stopped the entire worker. Requests already waiting in the channel lost their response sender, and events produced earlier in the failing pump call were discarded.

## Changes

The engine emits a terminal `Failed` event carrying the request ID and error. On a recoverable prefill failure it can admit another request into the same free slot. A recoverable decode failure retires every active row in that bucket because the engine has no logits for that step. Both paths preserve other events already produced by the pump.

IREE status codes 13, 14, and 15 or three consecutive failed decode steps stop the worker. A successful decode resets the counter. On shutdown after a fatal error, the worker answers active requests, requests awaiting media preprocessing, and generation requests queued in its receiver.

## Regression coverage

Scripted worker tests check terminal events and subsequent service. Device fixtures inject prefill and decode errors, compare surviving and replacement token streams with the reference engine, and check the decode failure threshold. The tests cover dense attention, synthetic Mamba2, and a real Mamba2 checkpoint.

All 21 worker tests passed. The dense and recurrent suites passed all 15 device tests on each of IREE local-task and HIP (gfx1151), including the real Mamba2-130M checkpoint. A live server rejected a 50-token prompt against a 32-token capacity and returned HTTP 200 with two generated tokens for the next request. For the server run, a temporary copy of the checkpoint config represented the upper time-step limit as the largest finite double so the strict JSON parser could load it.
