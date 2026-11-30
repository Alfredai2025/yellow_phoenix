//! Learner: the B→A leg.
//!
//! `Ring::report_success` and `Ring::report_failure` in lib.rs implement the
//! two halves of the learning rule:
//!   - verified success → overwrite the recognized pair's answer (key and
//!     position untouched) or append a new pair at the MRU end;
//!   - failure → DO NOTHING (Law 2, the most load-bearing clause: failure
//!     reports are stop-rule-tax polluted; failure-eviction measured −8.7pp
//!     under 30% drift).
//!
//! This module exists as the home of the learning rule's documentation so
//! the rationale lives beside the organs. There is deliberately nothing here
//! to configure: the measured peak has no dials.
