# BM25v Research Document Index

Generated at: `2026-05-21`

## Purpose

This file is the navigation layer for BM25v research artifacts.

The historical files are intentionally not moved. Many reports cross-link to
each other and to generated benchmark artifacts, so moving files would create
unnecessary churn. This index defines which documents are authoritative for the
current productization decision and which documents are preserved as evidence.

## Current Authoritative Documents

| Document | Role |
| --- | --- |
| [BM25v Exploration Final Closeout](BM25v_Exploration_Final_Closeout.md) | Final exploration decision: Source-Union V0 is the productization baseline; Deep Fusion is research-only. |
| [BM25v Productization Plan](BM25v_Productization_Plan.md) | Next engineering plan for turning Source-Union V0 into a product path. |
| [BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md) | Active keep/cut/defer scope for current productization work. |
| [BM25v Product API Planning](BM25v_Product_API_Planning.md) | Public API direction after Deep Fusion was closed as product track. |
| [BM25v Source-Union V0 Report](BM25v_Source_Union_V0_Report.md) | Engineering evidence for q100/q300 C/Python parity, storage safety, and BM25 regression. |
| [BM25v Physical Ideas Round 2 Final Report](BM25v_Physical_Ideas_Round2_Final_Report.md) | Final evidence for compact source shaping and the failed real-root Deep Fusion gate. |
| [BM25v Final Performance Squeeze Report](BM25v_Final_Performance_Squeeze_Report.md) | Final bounded BM25VP1/BM25VR2 performance pass before product/API work. |
| [BM25v RQ Vector Source Report](BM25v_RQ_Vector_Source_Report.md) | Current VectorChord/RabitQ-inspired internal vector-source upgrade gate. |

## Productization Baseline

These files define the implementation path that should receive engineering
time now.

| Document | Current status |
| --- | --- |
| [BM25v Source-Union V0 Report](BM25v_Source_Union_V0_Report.md) | Accepted baseline. |
| [BM25v Source-Union V0 Parity Report](BM25v_Source_Union_V0_Parity_Report.md) | Parity report for diagnostic implementation checks. |
| [BM25v Source-Union Contract Report](BM25v_Source_Union_Contract_Report.md) | Earlier source-union contract evidence; retained for contract details. |
| [BM25v Index-Relation Storage Design](BM25v_Index_Relation_Storage.md) | Storage direction for PostgreSQL-owned immutable generations. |
| [BM25v PostgreSQL Storage](BM25v_PostgreSQL_Storage.md) | PostgreSQL storage prototype details. |
| [BM25v PostgreSQL-Facing Prototype](BM25v_PostgreSQL_Prototype.md) | Prototype notes for PostgreSQL-facing diagnostics. |
| [BM25v Product API Planning](BM25v_Product_API_Planning.md) | API boundary and query wrapper direction. |
| [BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md) | Current source of truth for active, cut, and deferred product work. |
| [BM25v V1 Status](BM25v_V1_Status.md) | Prior V1 status snapshot; secondary to the final closeout. |

## Quality And Benchmark Evidence

These documents are evidence inputs. They should be read before changing gates
or making product claims.

| Document | Evidence type |
| --- | --- |
| [BM25v Recall Comparison Report](BM25v_Recall_Comparison_Report.md) | BM25-only vs BM25v recall comparison. |
| [BM25s vs BM25v BEIR15 q300 Quality Matrix](BM25v_BEIR15_BM25s_vs_BM25v_Q300_Report.md) | Current strict q300 same-window BM25s lexical vs BM25v product-wrapper quality matrix. |
| [BM25v Main Comparison](BM25v_Main_Comparison.md) | Main branch comparison notes. |
| [BM25v Main Full Matrix Comparison](BM25v_Main_Full_Matrix_Comparison.md) | Full matrix comparison with main. |
| [BM25v Readiness Gate Report](BM25v_Readiness_Gate_Report.md) | q100 readiness matrix. |
| [BM25v Readiness Gate Q300 Report](BM25v_Readiness_Gate_Q300_Report.md) | q300 readiness matrix. |
| [BM25v Benchmark Guide](BM25v_Benchmark_Guide.md) | Benchmark command and artifact guide. |
| [BM25v Embedding Model Comparison](BM25v_Embedding_Model_Comparison.md) | Snowflake vs BGE and RabitQ/ANN guard evidence. |
| [BM25v PreProductization Report](BM25v_PreProductization_Report.md) | Earlier pre-productization quality snapshot. |
| [BM25v Final Performance Squeeze Report](BM25v_Final_Performance_Squeeze_Report.md) | Current final bounded performance squeeze before product/API gate. |
| [BM25v RQ Vector Source Report](BM25v_RQ_Vector_Source_Report.md) | q100/q300 internal RQ-affine vector source diagnostics. |

## Research-Only / Hold Lines

These directions are preserved because they may become useful later, but they
should not block Source-Union V0 productization.

| Document | Status |
| --- | --- |
| [BM25v Deep Fusion Gate Plan](BM25v_Deep_Fusion_Gate_Plan.md) | Closed as product gate; useful for future deep-fusion research. |
| [BM25v Deep Fusion Gate Checkpoint](BM25v_Deep_Fusion_Gate_Checkpoint.md) | Evidence for compact graph, fused-probe, mutable-tail, and entry-source blockers. |
| [BM25v Deep Fusion Scheduler Oracle Report](BM25v_Deep_Fusion_Scheduler_Oracle_Report.md) | Scheduler oracle evidence; no product promotion. |
| [BM25v Field/Term Stored-Cell Sweep Report](BM25v_Field_Term_Cell_Sweep_Report.md) | q100 field/term frontier hold result. |
| [BM25v Field/Term Stored-Cell Sweep Q300 Report](BM25v_Field_Term_Cell_Sweep_Q300_Report.md) | q300 field/term frontier hold result. |
| [BM25v Frontier Next Phase Report](BM25v_Frontier_Next_Phase_Report.md) | Query-active, multiball, sparse lexical, and density allocator hold result. |
| [BM25v Field/Term Source Phase Plan](BM25v_Field_Term_Source_Phase_Plan.md) | Earlier field/term source design; superseded by hold results. |
| [BM25v Physical Ideas Round 2](BM25v_Physical_Ideas_Round2.md) | Broad seven-direction exploration notes. |
| [BM25v Physical Ideas Round 2 Planning](BM25v_Physical_Ideas_Round2_Planning.md) | Round 2 execution plan. |
| [BM25v Physical Ideas Round 2 Final Report](BM25v_Physical_Ideas_Round2_Final_Report.md) | Final research-only decision for Deep Fusion real roots. |

## Historical Exploration Archive

These files are retained as historical context and should not be treated as the
current plan unless explicitly cross-referenced by an authoritative document.

| Document | Notes |
| --- | --- |
| [BM25v Design](BM25v_Design.md) | Long-running design log. Use for background, not current planning. |
| [BM25v Research Plan](BM25v_Research_Plan.md) | Original research plan. |
| [BM25v Research Report](BM25v_Research_Report.md) | Literature and architecture research. |
| [BM25v Deep Engine Exploration Report](BM25v_Deep_Engine_Exploration_Report.md) | Early deep-engine exploration. |
| [BM25v Engine Exploration Closeout](BM25v_Engine_Exploration_Closeout.md) | Earlier pre-SQL closeout; superseded by final closeout for current direction. |
| [BM25v Milestone 2 Planning](BM25v_Milestone2_Planning.md) | Milestone 2 plan. |
| [BM25v Milestone2 Phase1 Report](BM25v_Milestone2_Phase1_Report.md) | Historical phase report. |
| [BM25v Milestone2 Phase2 Report](BM25v_Milestone2_Phase2_Report.md) | Historical phase report. |
| [BM25v Milestone2 Phase3 Report](BM25v_Milestone2_Phase3_Report.md) | Historical phase report. |
| [BM25v Milestone2 Phase4 Report](BM25v_Milestone2_Phase4_Report.md) | Historical phase report. |
| [BM25v Phase6 Report](BM25v_Phase6_Report.md) | Historical phase report. |
| [BM25v Phase7 Report](BM25v_Phase7_Report.md) | Historical phase report. |
| [BM25v Phase8 Report](BM25v_Phase8_Report.md) | Historical phase report. |
| [BM25v Phase9 Report](BM25v_Phase9_Report.md) | Historical phase report. |
| [BM25v Next Phase Report](BM25v_Next_Phase_Report.md) | Historical broad next-phase report. |
| [BM25v Automation Phase Plan](BM25v_Automation_Phase_Plan.md) | Historical automation plan. |
| [BM25v Tail-Aware Physical Source Plan](BM25v_Tail_Aware_Physical_Source_Plan.md) | Historical tail-aware proof source design. |
| [BM25v Tail Compact Source Design](BM25v_Tail_Compact_Source_Design.md) | Historical tail compact source design. |
| [BM25v Tail Compact Automation Plan](BM25v_Tail_Compact_Automation_Plan.md) | Historical tail compact automation plan. |
| [BM25v Tail PQ Automation Plan](BM25v_Tail_PQ_Automation_Plan.md) | Historical PQ ordering exploration. |

## Decision Rule

When documents disagree, use this priority order:

1. [BM25v Exploration Final Closeout](BM25v_Exploration_Final_Closeout.md)
2. [BM25v Productization Scope Cutline](BM25v_Productization_Scope_Cutline.md)
3. [BM25v Productization Plan](BM25v_Productization_Plan.md)
4. [BM25v Source-Union V0 Report](BM25v_Source_Union_V0_Report.md)
5. [BM25v Physical Ideas Round 2 Final Report](BM25v_Physical_Ideas_Round2_Final_Report.md)
6. Older phase reports and design logs
