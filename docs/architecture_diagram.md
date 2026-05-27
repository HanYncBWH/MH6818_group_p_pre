# Architecture Diagram - Market Simulation Foundation Model

This diagram is designed for the Person 2 section of the final report. It shows how sequential market data is transformed into simulated market trajectories and then into what-if execution decisions.

```mermaid
flowchart LR
    subgraph D[Data Layer]
        A1[Licensed Exchange LOB / ITCH Data]
        A2[Trades, Cancels, Order Flow]
        A3[Anonymised OMS / EMS Execution Records]
        A4[Market Rules: tick size, session, matching logic]
    end

    subgraph P[Preparation Layer]
        B1[Order Book Reconstruction]
        B2[As-of Feature Store]
        B3[Leakage-Safe Rolling Windows]
        B4[Microstructure Features: spread, depth, imbalance, volatility]
    end

    subgraph M[Foundation Model Layer]
        C1[Market State Encoder]
        C2[User Order Control Tokens]
        C3[Conditional Trajectory Generator]
        C4[Order-Level / Order-Batch Decoder]
    end

    subgraph S[Simulation Layer]
        D1[Generated Market Orders]
        D2[Injected Parent / Child Orders]
        D3[Simulated Clearing House]
        D4[Future Market Trajectories]
    end

    subgraph O[Decision Layer]
        E1[Impact Metrics: shortfall, spread widening, depth depletion]
        E2[Path Distribution: expected, p50, p95, worst case]
        E3[Execution Recommendation: proceed, slow down, split, defer]
        E4[Human Trader Review]
    end

    subgraph G[Governance and Monitoring]
        F1[Validity Checks]
        F2[Realised-vs-Simulated Cost Monitoring]
        F3[Drift / Stress Alerts]
        F4[Model Retraining Loop]
    end

    A1 --> B1
    A2 --> B1
    A3 --> B2
    A4 --> D3
    B1 --> B2
    B2 --> B3
    B3 --> B4
    B4 --> C1
    C1 --> C3
    C2 --> C3
    C3 --> C4
    C4 --> D1
    C2 --> D2
    D1 --> D3
    D2 --> D3
    D3 --> D4
    D4 --> E1
    E1 --> E2
    E2 --> E3
    E3 --> E4
    D4 --> F1
    E1 --> F2
    F2 --> F3
    F3 --> F4
    F4 --> C1
```

## How To Explain This Diagram in the Report

The architecture separates **market dynamics learning** from **execution decision translation**. The Market State Encoder learns the current liquidity and order-flow regime from leakage-safe sequential inputs. The Conditional Trajectory Generator then simulates future market paths under a user-injected order. A simulated clearing-house layer enforces market mechanics so that generated trajectories remain economically meaningful. Finally, the decision layer converts the path distribution into execution metrics such as expected shortfall, p95 cost, spread widening and depth depletion.

The key research contribution is the shift from point prediction to **counterfactual simulation**. Instead of asking only where the price may move, the system asks how the desk's own order may change the market state and execution cost.

