//! MenteDB Server: REST API, gRPC, WebSocket, and auth layer.
//!
//! This crate implements the network facing server for MenteDB:
//!
//! - [`auth`]: JWT token creation, validation, and middleware
//! - [`extraction_queue`]: Background extraction queue with bounded concurrency
//! - [`handlers`]: Axum request handlers for memory CRUD and search
//! - [`handlers_memory_tool`]: Backend for the client side memory tool
//! - [`routes`]: Router construction with middleware stack
//! - [`state`]: Shared application state (database handle, config)
//! - [`websocket`]: Real time memory event streaming
//! - [`grpc`]: Protocol Buffers based memory and cognition services
//! - [`rate_limit`]: Token bucket rate limiter
//! - [`error`]: Unified API error type with HTTP status mapping

/// JWT authentication and authorization.
pub mod auth;
pub mod cluster;
/// Bundled management console served at /console.
pub mod console;
/// Named per-tenant databases.
pub mod databases;
/// Unified API error type.
pub mod error;
/// Background extraction queue with bounded concurrency.
pub mod extraction_queue;
/// gRPC service implementations for memory and cognition.
pub mod grpc;
/// HTTP request handlers for the REST API.
pub mod handlers;
/// Memory feature endpoints.
mod handlers_intentions;
pub mod handlers_memory;
/// Memory tool endpoint: `/memories` file commands for the client side memory tool.
pub mod handlers_memory_tool;
/// Operations endpoints.
pub mod handlers_ops;
/// Hosting endpoints and middleware: paged lists, in place updates, scoped
/// drops, batch search, deadlines and the enrichment pool.
pub mod hosting;
/// Rule based maintenance sweep (consolidate, decay, archive).
pub mod maintenance;
pub mod metrics;
/// Token bucket rate limiting middleware.
pub mod rate_limit;
/// Axum router construction.
pub mod routes;
/// Shared application state.
pub mod state;
/// WebSocket handler for real time event streaming.
pub mod websocket;
