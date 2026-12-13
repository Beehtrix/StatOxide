//! Structural Causal Models (ADMG), exact $O(|V| + |E|)$ Bayes-Ball $d$-separation,
//! graphical Backdoor / Frontdoor / Instrumental Variable discovery, and the complete
//! Shpitser–Pearl (2006) recursive `ID` identification algorithm.

use std::collections::VecDeque;
use std::fmt;

use indexmap::{IndexMap, IndexSet};
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult};

/// Symbolic interventional probability expression produced by the Shpitser–Pearl `ID` algorithm.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProbExpr {
    /// Joint observational distribution $P(V)$.
    Joint {
        /// Ordered variable names in the joint distribution.
        vars: Vec<String>,
    },
    /// Conditional (or marginal, when `given` is empty) probability $P(\text{target} \mid \text{given})$.
    Conditional {
        /// Target variable(s).
        target: Vec<String>,
        /// Conditioning variable(s).
        given: Vec<String>,
    },
    /// Marginalization $\sum_{\text{sum\_vars}} \text{body}$.
    Sum {
        /// Variables summed out.
        sum_vars: Vec<String>,
        /// Expression inside the summation.
        body: Box<ProbExpr>,
    },
    /// Product $\prod_k \text{factors}_k$.
    Product {
        /// Multiplicative factors.
        factors: Vec<ProbExpr>,
    },
    /// Ratio $\text{numerator} / \text{denominator}$ (e.g., conditioning a derived c-factor).
    Fraction {
        /// Numerator expression.
        numerator: Box<ProbExpr>,
        /// Denominator expression.
        denominator: Box<ProbExpr>,
    },
}

impl ProbExpr {
    fn product(factors: Vec<Self>) -> Self {
        let mut flat = Vec::with_capacity(factors.len());
        for f in factors {
            match f {
                Self::Product { factors: inner } => flat.extend(inner),
                other => flat.push(other),
            }
        }
        if flat.len() == 1 {
            flat.pop().unwrap_or(Self::Product { factors: vec![] })
        } else {
            Self::Product { factors: flat }
        }
    }

    fn sum_out(sum_vars: Vec<String>, body: Self) -> Self {
        if sum_vars.is_empty() {
            return body;
        }
        match body {
            Self::Sum {
                sum_vars: mut inner,
                body: inner_body,
            } => {
                let mut merged = sum_vars;
                for v in inner.drain(..) {
                    if !merged.contains(&v) {
                        merged.push(v);
                    }
                }
                Self::Sum {
                    sum_vars: merged,
                    body: inner_body,
                }
            }
            other => Self::Sum {
                sum_vars,
                body: Box::new(other),
            },
        }
    }
}

impl fmt::Display for ProbExpr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Joint { vars } => write!(f, "P({})", vars.join(", ")),
            Self::Conditional { target, given } => {
                if given.is_empty() {
                    write!(f, "P({})", target.join(", "))
                } else {
                    write!(f, "P({} | {})", target.join(", "), given.join(", "))
                }
            }
            Self::Sum { sum_vars, body } => {
                write!(f, "sum_{{{}}} ({body})", sum_vars.join(", "))
            }
            Self::Product { factors } => {
                for (idx, factor) in factors.iter().enumerate() {
                    if idx > 0 {
                        f.write_str(" * ")?;
                    }
                    match factor {
                        Self::Sum { .. } | Self::Fraction { .. } => write!(f, "({factor})")?,
                        _ => write!(f, "{factor}")?,
                    }
                }
                Ok(())
            }
            Self::Fraction {
                numerator,
                denominator,
            } => write!(f, "({numerator}) / ({denominator})"),
        }
    }
}

/// Primary identification strategy associated with an identifiable causal query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IdentificationMethod {
    /// Identifiable directly via a valid backdoor adjustment set.
    Backdoor,
    /// Identifiable via a valid frontdoor mediator set (no valid backdoor set exists).
    Frontdoor,
    /// Identifiable via general Shpitser–Pearl c-component factorization (e.g., Napkin graph).
    GeneralId,
}

/// Complete causal identification verdict from [`CausalGraph::identify_causal_effect`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IdentificationResult {
    /// The causal effect $P(Y \mid \mathrm{do}(X))$ is nonparametrically identifiable.
    Identifiable {
        /// Primary identification classification.
        method: IdentificationMethod,
        /// Exact symbolic observational estimand returned by Shpitser–Pearl `ID`.
        estimand: ProbExpr,
        /// Minimal valid backdoor adjustment sets (empty if none exist).
        backdoor_sets: Vec<Vec<String>>,
        /// Minimal valid frontdoor mediator sets (empty if none exist).
        frontdoor_sets: Vec<Vec<String>>,
        /// Graphical instrumental variable candidates (unconditional, $W = \emptyset$).
        iv_candidates: Vec<String>,
    },
    /// The causal effect is NOT nonparametrically identifiable because a hedge $(F, F')$ exists.
    NonIdentifiable {
        /// Outer c-forest $F$ forming the hedge obstruction.
        hedge_f: Vec<String>,
        /// Inner c-forest $F' \subsetneq F$ forming the hedge obstruction.
        hedge_f_prime: Vec<String>,
        /// Graphical instrumental variable candidates (which may still identify LATE/linear effects).
        iv_candidates: Vec<String>,
    },
}

/// Acyclic Directed Mixed Graph (ADMG) representing a Structural Causal Model (SCM)
/// with both directed causal edges ($u \to v$) and bidirected latent-confounder arcs
/// ($u \leftrightarrow v$).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CausalGraph {
    nodes: IndexSet<String>,
    children: IndexMap<String, IndexSet<String>>,
    parents: IndexMap<String, IndexSet<String>>,
    bidirected: IndexMap<String, IndexSet<String>>,
}

impl CausalGraph {
    /// Create an empty causal graph.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Construct an ADMG from slices of directed `(u, v)` and bidirected `(u, v)` edges.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on self-loops, empty names, or directed cycles.
    pub fn from_edges(
        directed_edges: &[(&str, &str)],
        bidirected_edges: &[(&str, &str)],
    ) -> SoResult<Self> {
        let mut g = Self::new();
        for &(u, v) in directed_edges {
            g.add_directed(u, v)?;
        }
        for &(u, v) in bidirected_edges {
            g.add_bidirected(u, v)?;
        }
        Ok(g)
    }

    /// Parse a causal graph from a simplified Graphviz DOT or edge-list specification.
    ///
    /// Supports `digraph { ... }`, directed chains (`A -> B -> C`), bidirected arcs
    /// (`X <-> Y` or `X -> Y [dir=both]`), isolated node declarations, `;`/newline
    /// delimiters, and `//` or `#` line comments.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] on malformed syntax, self-loops, or directed cycles.
    pub fn from_dot(spec: &str) -> SoResult<Self> {
        let mut cleaned = String::with_capacity(spec.len());
        for line in spec.lines() {
            let no_slash = line.split("//").next().unwrap_or("");
            let no_hash = no_slash.split('#').next().unwrap_or("");
            cleaned.push_str(no_hash);
            cleaned.push('\n');
        }

        let body = if let (Some(open), Some(close)) = (cleaned.find('{'), cleaned.rfind('}')) {
            if close < open {
                return Err(SoError::InvalidInput(
                    "CausalGraph::from_dot: mismatched braces".to_owned(),
                ));
            }
            &cleaned[(open + 1)..close]
        } else {
            cleaned.as_str()
        };

        let mut g = Self::new();
        for raw_stmt in body.split([';', '\n']) {
            let stmt = raw_stmt.trim();
            if stmt.is_empty() {
                continue;
            }
            let lower = stmt.to_ascii_lowercase();
            if lower.starts_with("graph ")
                || lower.starts_with("node ")
                || lower.starts_with("edge ")
                || lower.starts_with("rankdir")
            {
                continue;
            }

            // Split off optional Graphviz attribute block `[...]`.
            let (edge_part, attr_part) = if let Some(b_start) = stmt.find('[') {
                let b_end = stmt.rfind(']').ok_or_else(|| {
                    SoError::InvalidInput(format!(
                        "CausalGraph::from_dot: unclosed attribute bracket in `{stmt}`"
                    ))
                })?;
                (stmt[..b_start].trim(), stmt[(b_start + 1)..b_end].trim())
            } else {
                (stmt, "")
            };
            if edge_part.is_empty() {
                continue;
            }

            let attr_bidirected = attr_part
                .to_ascii_lowercase()
                .replace(' ', "")
                .contains("dir=both");

            // Tokenize chain separated by `<->` or `->` or `--`.
            let mut cursor = edge_part;
            let mut first_node: Option<String> = None;
            let mut pending_op: Option<&str> = None;

            while !cursor.is_empty() {
                let next_bi = cursor.find("<->").map(|pos| (pos, "<->"));
                let next_dir = cursor.find("->").map(|pos| (pos, "->"));
                let next_undir = cursor.find("--").map(|pos| (pos, "--"));
                let earliest = [next_bi, next_dir, next_undir]
                    .into_iter()
                    .flatten()
                    .min_by_key(|&(pos, _)| pos);

                let (node_raw, next_op, rest) = match earliest {
                    Some((pos, op)) => (&cursor[..pos], Some(op), &cursor[(pos + op.len())..]),
                    None => (cursor, None, ""),
                };

                let node = parse_dot_ident(node_raw)?;
                if let (Some(prev), Some(op)) = (&first_node, pending_op) {
                    if op == "<->" || op == "--" || attr_bidirected {
                        g.add_bidirected(prev, &node)?;
                    } else {
                        g.add_directed(prev, &node)?;
                    }
                } else {
                    g.add_node(&node)?;
                }

                first_node = Some(node);
                pending_op = next_op;
                cursor = rest;
            }
            if pending_op.is_some() {
                return Err(SoError::InvalidInput(format!(
                    "CausalGraph::from_dot: trailing edge operator in `{stmt}`"
                )));
            }
        }
        Ok(g)
    }

    /// Insert a node into the graph (idempotent).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `name` is empty or whitespace-only.
    pub fn add_node(&mut self, name: impl AsRef<str>) -> SoResult<&mut Self> {
        let key = name.as_ref().trim();
        if key.is_empty() {
            return Err(SoError::InvalidInput(
                "CausalGraph node name must be non-empty".to_owned(),
            ));
        }
        if !self.nodes.contains(key) {
            let owned = key.to_owned();
            self.nodes.insert(owned.clone());
            self.children.entry(owned.clone()).or_default();
            self.parents.entry(owned.clone()).or_default();
            self.bidirected.entry(owned).or_default();
        }
        Ok(self)
    }

    /// Add a directed causal edge `from -> to`, validating strict acyclicity.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `from == to`, names are empty, or adding the
    /// edge creates a directed cycle.
    pub fn add_directed(&mut self, from: &str, to: &str) -> SoResult<&mut Self> {
        let u = from.trim();
        let v = to.trim();
        if u.is_empty() || v.is_empty() {
            return Err(SoError::InvalidInput(
                "CausalGraph directed edge endpoints must be non-empty".to_owned(),
            ));
        }
        if u == v {
            return Err(SoError::InvalidInput(format!(
                "CausalGraph forbids self-loop `{u} -> {v}`"
            )));
        }
        self.add_node(u)?;
        self.add_node(v)?;

        // Check whether `u` is already reachable from `v` (which would form a cycle).
        if self.descendants_set(&indexset_single(v)).contains(u) {
            return Err(SoError::InvalidInput(format!(
                "adding directed edge `{u} -> {v}` creates a cycle"
            )));
        }
        if let Some(ch) = self.children.get_mut(u) {
            ch.insert(v.to_owned());
        }
        if let Some(pa) = self.parents.get_mut(v) {
            pa.insert(u.to_owned());
        }
        Ok(self)
    }

    /// Add a symmetric bidirected latent-confounder arc `u <-> v`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `u == v` or names are empty.
    pub fn add_bidirected(&mut self, u: &str, v: &str) -> SoResult<&mut Self> {
        let a = u.trim();
        let b = v.trim();
        if a.is_empty() || b.is_empty() {
            return Err(SoError::InvalidInput(
                "CausalGraph bidirected edge endpoints must be non-empty".to_owned(),
            ));
        }
        if a == b {
            return Err(SoError::InvalidInput(format!(
                "CausalGraph forbids bidirected self-loop `{a} <-> {b}`"
            )));
        }
        self.add_node(a)?;
        self.add_node(b)?;
        if let Some(bi_a) = self.bidirected.get_mut(a) {
            bi_a.insert(b.to_owned());
        }
        if let Some(bi_b) = self.bidirected.get_mut(b) {
            bi_b.insert(a.to_owned());
        }
        Ok(self)
    }

    /// Ordered node names in the graph.
    #[must_use]
    pub fn nodes(&self) -> Vec<String> {
        self.nodes.iter().cloned().collect()
    }

    /// Number of nodes $|V|$.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Returns `true` if the graph contains zero nodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Returns `true` if `node` exists in the graph.
    #[must_use]
    pub fn contains_node(&self, node: &str) -> bool {
        self.nodes.contains(node)
    }

    fn require_node(&self, node: &str) -> SoResult<()> {
        if !self.nodes.contains(node) {
            return Err(SoError::InvalidInput(format!(
                "node `{node}` does not exist in CausalGraph"
            )));
        }
        Ok(())
    }

    /// Direct parents $\mathrm{Pa}_G(v)$ of `node`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph.
    pub fn parents(&self, node: &str) -> SoResult<IndexSet<String>> {
        self.require_node(node)?;
        Ok(self.parents.get(node).cloned().unwrap_or_default())
    }

    /// Direct children $\mathrm{Ch}_G(v)$ of `node`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph.
    pub fn children(&self, node: &str) -> SoResult<IndexSet<String>> {
        self.require_node(node)?;
        Ok(self.children.get(node).cloned().unwrap_or_default())
    }

    /// Bidirected latent-confounder neighbors $\mathrm{Sp}_G(v)$ of `node`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph.
    pub fn bidirected_neighbors(&self, node: &str) -> SoResult<IndexSet<String>> {
        self.require_node(node)?;
        Ok(self.bidirected.get(node).cloned().unwrap_or_default())
    }

    /// Ancestors $\mathrm{An}_G(S)$ (inclusive of `targets`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any target node is missing from the graph.
    pub fn ancestors(&self, targets: &[&str]) -> SoResult<IndexSet<String>> {
        let mut seeds = IndexSet::with_capacity(targets.len());
        for &t in targets {
            self.require_node(t)?;
            seeds.insert(t.to_owned());
        }
        Ok(self.ancestors_set(&seeds))
    }

    fn ancestors_set(&self, seeds: &IndexSet<String>) -> IndexSet<String> {
        let mut visited = IndexSet::new();
        let mut queue = VecDeque::new();
        for s in seeds {
            if self.nodes.contains(s) && visited.insert(s.clone()) {
                queue.push_back(s.clone());
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(pa) = self.parents.get(&curr) {
                for p in pa {
                    if visited.insert(p.clone()) {
                        queue.push_back(p.clone());
                    }
                }
            }
        }
        visited
    }

    /// Descendants $\mathrm{De}_G(S)$ (inclusive of `targets`).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any target node is missing from the graph.
    pub fn descendants(&self, targets: &[&str]) -> SoResult<IndexSet<String>> {
        let mut seeds = IndexSet::with_capacity(targets.len());
        for &t in targets {
            self.require_node(t)?;
            seeds.insert(t.to_owned());
        }
        Ok(self.descendants_set(&seeds))
    }

    fn descendants_set(&self, seeds: &IndexSet<String>) -> IndexSet<String> {
        let mut visited = IndexSet::new();
        let mut queue = VecDeque::new();
        for s in seeds {
            if self.nodes.contains(s) && visited.insert(s.clone()) {
                queue.push_back(s.clone());
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(ch) = self.children.get(&curr) {
                for c in ch {
                    if visited.insert(c.clone()) {
                        queue.push_back(c.clone());
                    }
                }
            }
        }
        visited
    }

    /// Markov blanket of `node` (generalized to ADMGs; equals
    /// $\mathrm{Pa}(v) \cup \mathrm{Ch}(v) \cup \mathrm{Pa}(\mathrm{Ch}(v)) \setminus \{v\}$ on DAGs).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph.
    pub fn markov_blanket(&self, node: &str) -> SoResult<IndexSet<String>> {
        self.require_node(node)?;
        let mut mb = IndexSet::new();
        let dist = self.c_component_of_unchecked(node);
        for d in &dist {
            mb.insert(d.clone());
            if let Some(pa) = self.parents.get(d) {
                for p in pa {
                    mb.insert(p.clone());
                }
            }
        }
        if let Some(ch) = self.children.get(node) {
            for c in ch {
                mb.insert(c.clone());
                let c_dist = self.c_component_of_unchecked(c);
                for cd in &c_dist {
                    mb.insert(cd.clone());
                    if let Some(pa) = self.parents.get(cd) {
                        for p in pa {
                            mb.insert(p.clone());
                        }
                    }
                }
            }
        }
        mb.shift_remove(node);
        Ok(mb)
    }

    /// Deterministic topological ordering of all nodes via Kahn's algorithm.
    #[must_use]
    pub fn topological_order(&self) -> Vec<String> {
        let mut in_deg: IndexMap<&str, usize> = IndexMap::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let deg = self.parents.get(node).map_or(0, IndexSet::len);
            in_deg.insert(node.as_str(), deg);
        }
        let mut ready: VecDeque<&str> = VecDeque::new();
        for (&node, &deg) in &in_deg {
            if deg == 0 {
                ready.push_back(node);
            }
        }
        let mut order = Vec::with_capacity(self.nodes.len());
        while let Some(u) = ready.pop_front() {
            order.push(u.to_owned());
            if let Some(ch) = self.children.get(u) {
                for c in ch {
                    if let Some(deg) = in_deg.get_mut(c.as_str()) {
                        *deg = deg.saturating_sub(1);
                        if *deg == 0 {
                            ready.push_back(c.as_str());
                        }
                    }
                }
            }
        }
        order
    }

    /// Confounded components (c-components / districts): connected components of the
    /// bidirected subgraph $E_{\leftrightarrow}$.
    #[must_use]
    pub fn c_components(&self) -> Vec<IndexSet<String>> {
        let mut visited: IndexSet<String> = IndexSet::with_capacity(self.nodes.len());
        let mut comps = Vec::new();
        for node in &self.nodes {
            if visited.contains(node) {
                continue;
            }
            let comp = self.c_component_of_unchecked(node);
            for v in &comp {
                visited.insert(v.clone());
            }
            comps.push(comp);
        }
        comps
    }

    /// Confounded component (district) containing `node`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `node` is not in the graph.
    pub fn c_component_of(&self, node: &str) -> SoResult<IndexSet<String>> {
        self.require_node(node)?;
        Ok(self.c_component_of_unchecked(node))
    }

    fn c_component_of_unchecked(&self, start: &str) -> IndexSet<String> {
        let mut comp = IndexSet::new();
        let mut queue = VecDeque::new();
        if self.nodes.contains(start) {
            comp.insert(start.to_owned());
            queue.push_back(start.to_owned());
        }
        while let Some(u) = queue.pop_front() {
            if let Some(bi) = self.bidirected.get(&u) {
                for b in bi {
                    if comp.insert(b.clone()) {
                        queue.push_back(b.clone());
                    }
                }
            }
        }
        // Preserve canonical node insertion ordering within each c-component.
        self.nodes
            .iter()
            .filter(|n| comp.contains(*n))
            .cloned()
            .collect()
    }

    /// Induced subgraph $G\[S\]$ keeping only nodes in `keep` and edges with both endpoints in `keep`.
    #[must_use]
    pub fn induced_subgraph(&self, keep: &IndexSet<String>) -> Self {
        let mut g = Self::new();
        for node in &self.nodes {
            if keep.contains(node) {
                g.nodes.insert(node.clone());
                g.children.insert(node.clone(), IndexSet::new());
                g.parents.insert(node.clone(), IndexSet::new());
                g.bidirected.insert(node.clone(), IndexSet::new());
            }
        }
        for u in &g.nodes {
            if let Some(ch) = self.children.get(u) {
                for v in ch {
                    if keep.contains(v) {
                        if let Some(g_ch) = g.children.get_mut(u) {
                            g_ch.insert(v.clone());
                        }
                        if let Some(g_pa) = g.parents.get_mut(v) {
                            g_pa.insert(u.clone());
                        }
                    }
                }
            }
            if let Some(bi) = self.bidirected.get(u) {
                for v in bi {
                    if keep.contains(v)
                        && let Some(g_bi) = g.bidirected.get_mut(u)
                    {
                        g_bi.insert(v.clone());
                    }
                }
            }
        }
        g
    }

    /// Subgraph $G \setminus S$ obtained by removing all nodes in `drop`.
    #[must_use]
    pub fn remove_nodes(&self, drop: &IndexSet<String>) -> Self {
        let keep: IndexSet<String> = self
            .nodes
            .iter()
            .filter(|n| !drop.contains(*n))
            .cloned()
            .collect();
        self.induced_subgraph(&keep)
    }

    /// Interventional mutilated graph $G_{\overline{X}}$: removes all directed edges INTO
    /// $X$ and all bidirected arcs incident to $X$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any node in `x` does not exist in the graph.
    pub fn mutilate_incoming(&self, x: &[&str]) -> SoResult<Self> {
        let mut set = IndexSet::with_capacity(x.len());
        for &node in x {
            self.require_node(node)?;
            set.insert(node.to_owned());
        }
        Ok(self.mutilate_incoming_set(&set))
    }

    fn mutilate_incoming_set(&self, x: &IndexSet<String>) -> Self {
        let mut g = self.clone();
        for node in x {
            if let Some(pa_set) = g.parents.get(node).cloned() {
                for p in pa_set {
                    if let Some(ch) = g.children.get_mut(&p) {
                        ch.shift_remove(node);
                    }
                }
            }
            if let Some(pa) = g.parents.get_mut(node) {
                pa.clear();
            }
            if let Some(bi_set) = g.bidirected.get(node).cloned() {
                for b in bi_set {
                    if let Some(bi_b) = g.bidirected.get_mut(&b) {
                        bi_b.shift_remove(node);
                    }
                }
            }
            if let Some(bi) = g.bidirected.get_mut(node) {
                bi.clear();
            }
        }
        g
    }

    /// Mutilated graph $G_{\underline{X}}$: removes all directed edges OUT OF $X$ while
    /// preserving all incoming directed edges and bidirected arcs.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any node in `x` does not exist in the graph.
    pub fn mutilate_outgoing(&self, x: &[&str]) -> SoResult<Self> {
        let mut set = IndexSet::with_capacity(x.len());
        for &node in x {
            self.require_node(node)?;
            set.insert(node.to_owned());
        }
        Ok(self.mutilate_outgoing_set(&set))
    }

    fn mutilate_outgoing_set(&self, x: &IndexSet<String>) -> Self {
        let mut g = self.clone();
        for node in x {
            if let Some(ch_set) = g.children.get(node).cloned() {
                for c in ch_set {
                    if let Some(pa) = g.parents.get_mut(&c) {
                        pa.shift_remove(node);
                    }
                }
            }
            if let Some(ch) = g.children.get_mut(node) {
                ch.clear();
            }
        }
        g
    }

    /// Exact $O(|V| + |E|)$ Bayes-Ball $d$-separation (m-separation) query $X \perp_G Y \mid Z$
    /// supporting full ADMGs (both directed edges and bidirected latent-confounder arcs).
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any node in `x`, `y`, or `z` does not exist in `self`.
    pub fn is_d_separated(&self, x: &[&str], y: &[&str], z: &[&str]) -> SoResult<bool> {
        let mut x_set = IndexSet::with_capacity(x.len());
        for &v in x {
            self.require_node(v)?;
            x_set.insert(v.to_owned());
        }
        let mut y_set = IndexSet::with_capacity(y.len());
        for &v in y {
            self.require_node(v)?;
            y_set.insert(v.to_owned());
        }
        let mut z_set = IndexSet::with_capacity(z.len());
        for &v in z {
            self.require_node(v)?;
            z_set.insert(v.to_owned());
        }
        Ok(self.is_d_separated_sets(&x_set, &y_set, &z_set))
    }

    fn is_d_separated_sets(
        &self,
        x: &IndexSet<String>,
        y: &IndexSet<String>,
        z: &IndexSet<String>,
    ) -> bool {
        if x.is_empty() || y.is_empty() {
            return true;
        }
        // Any shared node outside Z is trivially d-connected.
        for s in x {
            if y.contains(s) && !z.contains(s) {
                return false;
            }
        }

        let an_z = self.ancestors_set(z);
        // State `(node_idx, incoming_arrowhead)`:
        // - `false`: arrived via a tail (`node -> child`), moving upward.
        // - `true`: arrived via an arrowhead (`parent -> node` or `spouse <-> node`).
        let n = self.nodes.len();
        let mut visited_tail = vec![false; n];
        let mut visited_head = vec![false; n];
        let mut queue: VecDeque<(usize, bool)> = VecDeque::new();

        for s in x {
            if z.contains(s) {
                continue;
            }
            if let Some(idx) = self.nodes.get_index_of(s) {
                // From source `s` not in `Z`, entering via `false` traverses Pa, Ch, and Bi.
                if !visited_tail[idx] {
                    visited_tail[idx] = true;
                    queue.push_back((idx, false));
                }
            }
        }

        while let Some((u_idx, incoming_head)) = queue.pop_front() {
            let Some(u_name) = self.nodes.get_index(u_idx) else {
                continue;
            };
            if y.contains(u_name) && !x.contains(u_name) {
                return false;
            }
            let in_z = z.contains(u_name);

            if !incoming_head {
                // Arrived via tail (non-collider for Pa, Ch, and Bi): open iff u not in Z.
                if !in_z {
                    if let Some(pa) = self.parents.get(u_name) {
                        for p in pa {
                            if let Some(p_idx) = self.nodes.get_index_of(p)
                                && !visited_tail[p_idx]
                            {
                                visited_tail[p_idx] = true;
                                queue.push_back((p_idx, false));
                            }
                        }
                    }
                    if let Some(ch) = self.children.get(u_name) {
                        for c in ch {
                            if let Some(c_idx) = self.nodes.get_index_of(c)
                                && !visited_head[c_idx]
                            {
                                visited_head[c_idx] = true;
                                queue.push_back((c_idx, true));
                            }
                        }
                    }
                    if let Some(bi) = self.bidirected.get(u_name) {
                        for b in bi {
                            if let Some(b_idx) = self.nodes.get_index_of(b)
                                && !visited_head[b_idx]
                            {
                                visited_head[b_idx] = true;
                                queue.push_back((b_idx, true));
                            }
                        }
                    }
                }
            } else {
                // Arrived via arrowhead:
                // 1. Continue to children (`... -> u -> c`, non-collider): open iff u not in Z.
                if !in_z && let Some(ch) = self.children.get(u_name) {
                    for c in ch {
                        if let Some(c_idx) = self.nodes.get_index_of(c)
                            && !visited_head[c_idx]
                        {
                            visited_head[c_idx] = true;
                            queue.push_back((c_idx, true));
                        }
                    }
                }
                // 2. Bounce at collider (`... -> u <- p` or `... -> u <-> b`): open iff u in An(Z).
                if an_z.contains(u_name) {
                    if let Some(pa) = self.parents.get(u_name) {
                        for p in pa {
                            if let Some(p_idx) = self.nodes.get_index_of(p)
                                && !visited_tail[p_idx]
                            {
                                visited_tail[p_idx] = true;
                                queue.push_back((p_idx, false));
                            }
                        }
                    }
                    if let Some(bi) = self.bidirected.get(u_name) {
                        for b in bi {
                            if let Some(b_idx) = self.nodes.get_index_of(b)
                                && !visited_head[b_idx]
                            {
                                visited_head[b_idx] = true;
                                queue.push_back((b_idx, true));
                            }
                        }
                    }
                }
            }
        }
        true
    }

    /// Test Pearl's exact Backdoor Criterion for adjustment set `z` on an ADMG:
    /// 1. No node in `z` is a descendant of `treatment` (nor equal to `treatment` or `outcome`).
    /// 2. `z` $d$-separates `treatment` and `outcome` in $G_{\underline{\text{treatment}}}$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any referenced node is missing or `treatment == outcome`.
    pub fn is_valid_backdoor_set(
        &self,
        treatment: &str,
        outcome: &str,
        z: &[&str],
    ) -> SoResult<bool> {
        self.require_node(treatment)?;
        self.require_node(outcome)?;
        if treatment == outcome {
            return Err(SoError::InvalidInput(
                "treatment and outcome must be distinct nodes".to_owned(),
            ));
        }
        let mut z_set = IndexSet::with_capacity(z.len());
        for &v in z {
            self.require_node(v)?;
            z_set.insert(v.to_owned());
        }
        let de_x = self.descendants_set(&indexset_single(treatment));
        let g_x_under = self.mutilate_outgoing_set(&indexset_single(treatment));
        Ok(Self::check_backdoor_precomputed(
            treatment, outcome, &z_set, &de_x, &g_x_under,
        ))
    }

    fn check_backdoor_precomputed(
        treatment: &str,
        outcome: &str,
        z_set: &IndexSet<String>,
        de_x: &IndexSet<String>,
        g_x_under: &Self,
    ) -> bool {
        if z_set.contains(treatment) || z_set.contains(outcome) {
            return false;
        }
        for node in z_set {
            if de_x.contains(node) {
                return false;
            }
        }
        let x_set = indexset_single(treatment);
        let y_set = indexset_single(outcome);
        g_x_under.is_d_separated_sets(&x_set, &y_set, z_set)
    }

    /// Discover minimal valid backdoor adjustment sets for `(treatment, outcome)`.
    ///
    /// For graphs with $\le 16$ non-descendant candidate covariates, enumerates all minimal
    /// valid backdoor sets in increasing cardinality order; for larger graphs, uses
    /// polynomial-time constructive pruning from canonical ancestor/parent candidate sets.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `treatment` or `outcome` is missing or equal.
    pub fn find_backdoor_sets(&self, treatment: &str, outcome: &str) -> SoResult<Vec<Vec<String>>> {
        self.require_node(treatment)?;
        self.require_node(outcome)?;
        if treatment == outcome {
            return Err(SoError::InvalidInput(
                "treatment and outcome must be distinct nodes".to_owned(),
            ));
        }

        let de_x = self.descendants_set(&indexset_single(treatment));
        let g_x_under = self.mutilate_outgoing_set(&indexset_single(treatment));
        let candidates: Vec<String> = self
            .nodes
            .iter()
            .filter(|n| n.as_str() != outcome && !de_x.contains(*n))
            .cloned()
            .collect();

        if candidates.len() <= 16 {
            let mut minimal_sets: Vec<IndexSet<String>> = Vec::new();
            let m = candidates.len();
            let mut combo = Vec::new();

            for target_k in 0..=m {
                enumerate_combinations(m, target_k, 0, &mut combo, &mut |picked| {
                    let z_set: IndexSet<String> =
                        picked.iter().map(|&idx| candidates[idx].clone()).collect();
                    if minimal_sets.iter().any(|ms| ms.is_subset(&z_set)) {
                        return;
                    }
                    if Self::check_backdoor_precomputed(
                        treatment, outcome, &z_set, &de_x, &g_x_under,
                    ) {
                        minimal_sets.push(z_set);
                    }
                });
            }
            return Ok(minimal_sets
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect());
        }

        // Polynomial-time fallback for large graphs (> 16 candidates).
        let mut results: Vec<IndexSet<String>> = Vec::new();
        let seeds: Vec<IndexSet<String>> = vec![
            IndexSet::new(),
            self.parents
                .get(treatment)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|n| n != outcome && !de_x.contains(n))
                .collect(),
            {
                let mut xy = IndexSet::new();
                xy.insert(treatment.to_owned());
                xy.insert(outcome.to_owned());
                g_x_under
                    .ancestors_set(&xy)
                    .into_iter()
                    .filter(|n| n != outcome && !de_x.contains(n))
                    .collect()
            },
        ];

        for seed in seeds {
            if !Self::check_backdoor_precomputed(treatment, outcome, &seed, &de_x, &g_x_under) {
                continue;
            }
            let mut pruned = seed;
            let items: Vec<String> = pruned.iter().cloned().collect();
            for item in items {
                let mut trial = pruned.clone();
                trial.shift_remove(&item);
                if Self::check_backdoor_precomputed(treatment, outcome, &trial, &de_x, &g_x_under) {
                    pruned = trial;
                }
            }
            if !results.iter().any(|existing| existing == &pruned) {
                results.push(pruned);
            }
        }
        Ok(results
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect())
    }

    /// Discover minimal valid frontdoor mediator sets $M \ne \emptyset$ satisfying Pearl's
    /// exact Frontdoor Criterion for `(treatment, outcome)`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `treatment` or `outcome` is missing or equal.
    pub fn find_frontdoor_sets(
        &self,
        treatment: &str,
        outcome: &str,
    ) -> SoResult<Vec<Vec<String>>> {
        self.require_node(treatment)?;
        self.require_node(outcome)?;
        if treatment == outcome {
            return Err(SoError::InvalidInput(
                "treatment and outcome must be distinct nodes".to_owned(),
            ));
        }

        let x_set = indexset_single(treatment);
        let y_set = indexset_single(outcome);
        let de_x = self.descendants_set(&x_set);
        let an_y = self.ancestors_set(&y_set);
        if !de_x.contains(outcome) {
            return Ok(Vec::new());
        }

        // Mediators must lie strictly on directed paths from treatment to outcome.
        let candidates: Vec<String> = self
            .nodes
            .iter()
            .filter(|n| {
                n.as_str() != treatment
                    && n.as_str() != outcome
                    && de_x.contains(*n)
                    && an_y.contains(*n)
            })
            .cloned()
            .collect();

        if candidates.is_empty() {
            return Ok(Vec::new());
        }

        let g_x_under = self.mutilate_outgoing_set(&x_set);
        let empty = IndexSet::new();
        let max_k = candidates.len().min(12);
        let mut minimal_sets: Vec<IndexSet<String>> = Vec::new();
        let mut combo = Vec::new();

        for target_k in 1..=max_k {
            enumerate_combinations(candidates.len(), target_k, 0, &mut combo, &mut |picked| {
                let m_set: IndexSet<String> =
                    picked.iter().map(|&idx| candidates[idx].clone()).collect();
                if minimal_sets.iter().any(|ms| ms.is_subset(&m_set)) {
                    return;
                }
                // 1. M intercepts all directed paths from X to Y.
                let g_no_m = self.remove_nodes(&m_set);
                if g_no_m.descendants_set(&x_set).contains(outcome) {
                    return;
                }
                // 2. No unblocked backdoor path from X to M.
                if !g_x_under.is_d_separated_sets(&x_set, &m_set, &empty) {
                    return;
                }
                // 3. All backdoor paths from M to Y are blocked by X.
                let g_m_under = self.mutilate_outgoing_set(&m_set);
                if !g_m_under.is_d_separated_sets(&m_set, &y_set, &x_set) {
                    return;
                }
                minimal_sets.push(m_set);
            });
        }

        Ok(minimal_sets
            .into_iter()
            .map(|s| s.into_iter().collect())
            .collect())
    }

    /// Discover graphical Instrumental Variable (IV) candidates $Z_i$ for `(treatment, outcome)`
    /// conditional on `conditioning_set` ($W$):
    /// 1. $W \cap \mathrm{De}_G(X) = \emptyset$ and $Z_i \notin \mathrm{De}_G(X) \cup \{Y\} \cup W$.
    /// 2. Relevance: $Z_i \not\perp_G X \mid W$.
    /// 3. Exclusion & Exogeneity: $Z_i \perp_{G_{\underline{X}}} Y \mid W$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if any referenced node is missing or `treatment == outcome`.
    pub fn find_instrumental_variables(
        &self,
        treatment: &str,
        outcome: &str,
        conditioning_set: &[&str],
    ) -> SoResult<Vec<String>> {
        self.require_node(treatment)?;
        self.require_node(outcome)?;
        if treatment == outcome {
            return Err(SoError::InvalidInput(
                "treatment and outcome must be distinct nodes".to_owned(),
            ));
        }

        let x_set = indexset_single(treatment);
        let y_set = indexset_single(outcome);
        let de_x = self.descendants_set(&x_set);
        let mut w_set = IndexSet::with_capacity(conditioning_set.len());
        for &w in conditioning_set {
            self.require_node(w)?;
            if de_x.contains(w) || w == outcome {
                return Ok(Vec::new());
            }
            w_set.insert(w.to_owned());
        }

        let g_x_under = self.mutilate_outgoing_set(&x_set);
        let mut ivs = Vec::new();
        for node in &self.nodes {
            if node == outcome || de_x.contains(node) || w_set.contains(node) {
                continue;
            }
            let z_single = indexset_single(node);
            let relevant = !self.is_d_separated_sets(&z_single, &x_set, &w_set);
            let exog_excl = g_x_under.is_d_separated_sets(&z_single, &y_set, &w_set);
            if relevant && exog_excl {
                ivs.push(node.clone());
            }
        }
        Ok(ivs)
    }

    /// Run the complete Shpitser–Pearl (2006) 7-line recursive `ID` algorithm for
    /// $P(\text{outcome} \mid \mathrm{do}(\text{treatment}))$, returning either an exact
    /// symbolic observational estimand or the exact obstructing hedge $(F, F')$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `treatment` or `outcome` is missing or equal.
    pub fn identify_causal_effect(
        &self,
        treatment: &str,
        outcome: &str,
    ) -> SoResult<IdentificationResult> {
        self.require_node(treatment)?;
        self.require_node(outcome)?;
        if treatment == outcome {
            return Err(SoError::InvalidInput(
                "treatment and outcome must be distinct nodes".to_owned(),
            ));
        }

        let backdoor_sets = self.find_backdoor_sets(treatment, outcome)?;
        let frontdoor_sets = self.find_frontdoor_sets(treatment, outcome)?;
        let iv_candidates = self.find_instrumental_variables(treatment, outcome, &[])?;

        let y_set = indexset_single(outcome);
        let x_set = indexset_single(treatment);
        let p_init = DistState::atomic(self.topological_order());

        match id_recursive(&y_set, &x_set, p_init, self) {
            Ok(estimand) => {
                let method = if !backdoor_sets.is_empty() {
                    IdentificationMethod::Backdoor
                } else if !frontdoor_sets.is_empty() {
                    IdentificationMethod::Frontdoor
                } else {
                    IdentificationMethod::GeneralId
                };
                Ok(IdentificationResult::Identifiable {
                    method,
                    estimand,
                    backdoor_sets,
                    frontdoor_sets,
                    iv_candidates,
                })
            }
            Err(HedgeFailure { f, f_prime }) => Ok(IdentificationResult::NonIdentifiable {
                hedge_f: f,
                hedge_f_prime: f_prime,
                iv_candidates,
            }),
        }
    }

    /// Run the complete Shpitser–Pearl (2006) `ID` algorithm for a general joint
    /// interventional query $P(Y \mid \mathrm{do}(X))$ over arbitrary disjoint sets $Y, X$.
    ///
    /// # Errors
    ///
    /// Returns [`SoError::InvalidInput`] if `y` is empty, `x` and `y` overlap, or any node is missing.
    pub fn identify_joint_effect(&self, y: &[&str], x: &[&str]) -> SoResult<IdentificationResult> {
        if y.is_empty() {
            return Err(SoError::InvalidInput(
                "identify_joint_effect requires non-empty outcome set `y`".to_owned(),
            ));
        }
        let mut y_set = IndexSet::with_capacity(y.len());
        for &node in y {
            self.require_node(node)?;
            y_set.insert(node.to_owned());
        }
        let mut x_set = IndexSet::with_capacity(x.len());
        for &node in x {
            self.require_node(node)?;
            if y_set.contains(node) {
                return Err(SoError::InvalidInput(format!(
                    "node `{node}` cannot appear in both treatment `x` and outcome `y`"
                )));
            }
            x_set.insert(node.to_owned());
        }

        let p_init = DistState::atomic(self.topological_order());
        match id_recursive(&y_set, &x_set, p_init, self) {
            Ok(estimand) => Ok(IdentificationResult::Identifiable {
                method: IdentificationMethod::GeneralId,
                estimand,
                backdoor_sets: Vec::new(),
                frontdoor_sets: Vec::new(),
                iv_candidates: Vec::new(),
            }),
            Err(HedgeFailure { f, f_prime }) => Ok(IdentificationResult::NonIdentifiable {
                hedge_f: f,
                hedge_f_prime: f_prime,
                iv_candidates: Vec::new(),
            }),
        }
    }
}

/// Internal symbolic distribution state maintaining the invariant `scope == V(G)`.
#[derive(Debug, Clone)]
struct DistState {
    expr: ProbExpr,
    scope: IndexSet<String>,
    is_atomic_joint: bool,
}

impl DistState {
    fn atomic(vars: Vec<String>) -> Self {
        let scope: IndexSet<String> = vars.iter().cloned().collect();
        let expr = ProbExpr::Joint { vars };
        Self {
            expr,
            scope,
            is_atomic_joint: true,
        }
    }

    fn derived(expr: ProbExpr, scope: IndexSet<String>) -> Self {
        Self {
            expr,
            scope,
            is_atomic_joint: false,
        }
    }

    fn marginalize_out(&self, drop: &IndexSet<String>) -> Self {
        let actual_drop: Vec<String> = self
            .scope
            .iter()
            .filter(|v| drop.contains(*v))
            .cloned()
            .collect();
        if actual_drop.is_empty() {
            return self.clone();
        }
        let next_scope: IndexSet<String> = self
            .scope
            .iter()
            .filter(|v| !drop.contains(*v))
            .cloned()
            .collect();
        if self.is_atomic_joint {
            let vars: Vec<String> = next_scope.iter().cloned().collect();
            Self {
                expr: ProbExpr::Conditional {
                    target: vars,
                    given: Vec::new(),
                },
                scope: next_scope,
                is_atomic_joint: true,
            }
        } else {
            Self {
                expr: ProbExpr::sum_out(actual_drop, self.expr.clone()),
                scope: next_scope,
                is_atomic_joint: false,
            }
        }
    }

    fn marginalize_to(&self, keep: &IndexSet<String>) -> ProbExpr {
        let drop: IndexSet<String> = self
            .scope
            .iter()
            .filter(|v| !keep.contains(*v))
            .cloned()
            .collect();
        self.marginalize_out(&drop).expr
    }

    fn conditional_factor(&self, var: &str, preds: &[String]) -> ProbExpr {
        if self.is_atomic_joint {
            return ProbExpr::Conditional {
                target: vec![var.to_owned()],
                given: preds.to_vec(),
            };
        }
        let mut keep_num = IndexSet::new();
        keep_num.insert(var.to_owned());
        let mut keep_den = IndexSet::new();
        for p in preds {
            if self.scope.contains(p) {
                keep_num.insert(p.clone());
                keep_den.insert(p.clone());
            }
        }
        let numerator = self.marginalize_to(&keep_num);
        if keep_den.is_empty() {
            numerator
        } else {
            let denominator = self.marginalize_to(&keep_den);
            ProbExpr::Fraction {
                numerator: Box::new(numerator),
                denominator: Box::new(denominator),
            }
        }
    }
}

struct HedgeFailure {
    f: Vec<String>,
    f_prime: Vec<String>,
}

/// Complete Shpitser–Pearl (2006) 7-line recursive `ID(y, x, P, G)` algorithm.
fn id_recursive(
    y: &IndexSet<String>,
    x: &IndexSet<String>,
    p: DistState,
    g: &CausalGraph,
) -> Result<ProbExpr, HedgeFailure> {
    let v = &g.nodes;

    // Line 1: If X is empty, return sum_{V \ Y} P(V).
    if x.is_empty() {
        return Ok(p.marginalize_to(y));
    }

    // Line 2: If V \ An_G(Y) is non-empty, marginalize non-ancestors and recurse.
    let an_y = g.ancestors_set(y);
    if an_y.len() < v.len() {
        let drop: IndexSet<String> = v.iter().filter(|n| !an_y.contains(*n)).cloned().collect();
        let p_new = p.marginalize_out(&drop);
        let g_new = g.induced_subgraph(&an_y);
        let x_new: IndexSet<String> = x.iter().filter(|n| an_y.contains(*n)).cloned().collect();
        return id_recursive(y, &x_new, p_new, &g_new);
    }

    // Line 3: Let W = (V \ X) \ An_{G_{\bar X}}(Y). If W != empty, intervene on X U W.
    let g_x_bar = g.mutilate_incoming_set(x);
    let an_y_xbar = g_x_bar.ancestors_set(y);
    let mut w_irr = IndexSet::new();
    for node in v {
        if !x.contains(node) && !an_y_xbar.contains(node) {
            w_irr.insert(node.clone());
        }
    }
    if !w_irr.is_empty() {
        let mut x_new = x.clone();
        for node in w_irr {
            x_new.insert(node);
        }
        return id_recursive(y, &x_new, p, g);
    }

    // Line 4: Factorize over c-components of G \ X if |C(G \ X)| > 1.
    let g_minus_x = g.remove_nodes(x);
    let comps_minus_x = g_minus_x.c_components();
    if comps_minus_x.len() > 1 {
        let mut factors = Vec::with_capacity(comps_minus_x.len());
        for s_i in &comps_minus_x {
            let x_sub: IndexSet<String> = v.iter().filter(|n| !s_i.contains(*n)).cloned().collect();
            let sub_expr = id_recursive(s_i, &x_sub, p.clone(), g)?;
            factors.push(sub_expr);
        }
        let sum_vars: Vec<String> = v
            .iter()
            .filter(|n| !y.contains(*n) && !x.contains(*n))
            .cloned()
            .collect();
        return Ok(ProbExpr::sum_out(sum_vars, ProbExpr::product(factors)));
    }

    let Some(s) = comps_minus_x.into_iter().next() else {
        return Ok(p.marginalize_to(y));
    };

    // Line 5: If C(G) = {G}, a hedge (F = V(G), F' = S) obstructs identification.
    let comps_g = g.c_components();
    if comps_g.len() == 1 {
        return Err(HedgeFailure {
            f: v.iter().cloned().collect(),
            f_prime: s.into_iter().collect(),
        });
    }

    let topo = g.topological_order();

    // Line 6: If S in C(G), return sum_{S \ Y} prod_{v_i in S} P(v_i | V_pi^{(< i)}).
    if comps_g.iter().any(|comp| comp == &s) {
        let mut factors = Vec::with_capacity(s.len());
        for (idx, v_i) in topo.iter().enumerate() {
            if s.contains(v_i) {
                factors.push(p.conditional_factor(v_i, &topo[..idx]));
            }
        }
        let sum_vars: Vec<String> = s.iter().filter(|n| !y.contains(*n)).cloned().collect();
        return Ok(ProbExpr::sum_out(sum_vars, ProbExpr::product(factors)));
    }

    // Line 7: Find S' in C(G) strictly containing S, construct c-factor P', and recurse.
    let Some(s_prime) = comps_g.into_iter().find(|comp| s.is_subset(comp)) else {
        return Err(HedgeFailure {
            f: v.iter().cloned().collect(),
            f_prime: s.into_iter().collect(),
        });
    };

    let mut p_prime_factors = Vec::with_capacity(s_prime.len());
    for (idx, v_i) in topo.iter().enumerate() {
        if s_prime.contains(v_i) {
            p_prime_factors.push(p.conditional_factor(v_i, &topo[..idx]));
        }
    }
    let p_prime = DistState::derived(ProbExpr::product(p_prime_factors), s_prime.clone());
    let x_new: IndexSet<String> = x.iter().filter(|n| s_prime.contains(*n)).cloned().collect();
    let g_new = g.induced_subgraph(&s_prime);
    id_recursive(y, &x_new, p_prime, &g_new)
}

fn indexset_single(name: &str) -> IndexSet<String> {
    let mut set = IndexSet::with_capacity(1);
    set.insert(name.to_owned());
    set
}

fn parse_dot_ident(raw: &str) -> SoResult<String> {
    let trimmed = raw.trim().trim_matches('"').trim_matches('\'').trim();
    if trimmed.is_empty() {
        return Err(SoError::InvalidInput(
            "CausalGraph::from_dot: empty node identifier".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

fn enumerate_combinations<F>(
    n: usize,
    k: usize,
    start: usize,
    current: &mut Vec<usize>,
    visitor: &mut F,
) where
    F: FnMut(&[usize]),
{
    if current.len() == k {
        visitor(current);
        return;
    }
    let need = k - current.len();
    if n - start < need {
        return;
    }
    for i in start..=(n - need) {
        current.push(i);
        enumerate_combinations(n, k, i + 1, current, visitor);
        current.pop();
    }
}
