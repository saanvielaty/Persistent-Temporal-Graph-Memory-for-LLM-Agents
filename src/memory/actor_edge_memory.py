from typing import Any, Dict, List, Optional, Set, Union

import numpy as np
import pandas as pd
import networkx as nx

import re
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import networkx as nx
import numpy as np
import pandas as pd


class BaselineGDELTGraphMemory:
    """Stage 1 Baseline Temporal Graph Memory built on networkx.MultiDiGraph.

    Maintains:
      1. Country nodes (keyed by 3-letter CAMEO CountryCode) and Sub-National/
         Organization/Leader Entity nodes (keyed by normalized ActorName).
      2. Structural affiliation edges: (Entity)-[:AFFILIATED_WITH]->(Country).
      3. Incremental timestamped event edges keyed by GlobalEventID added via
      add_batch().
    """

    QUAD_CLASS_LABELS: Dict[int, str] = {
        1: "Verbal Cooperation",
        2: "Material Cooperation",
        3: "Verbal Conflict",
        4: "Material Conflict",
    }

    # Common CAMEO Country Code <-> Country Name mapping for deterministic node typing
    CAMEO_COUNTRIES: Dict[str, str] = {
        "AFG": "AFGHANISTAN", "ALB": "ALBANIA", "DZA": "ALGERIA", "ARG": "ARGENTINA",
        "ARM": "ARMENIA", "AUS": "AUSTRALIA", "AUT": "AUSTRIA", "AZE": "AZERBAIJAN",
        "BHR": "BAHRAIN", "BGD": "BANGLADESH", "BLR": "BELARUS", "BEL": "BELGIUM",
        "BRA": "BRAZIL", "BGR": "BULGARIA", "CAN": "CANADA", "CHL": "CHILE",
        "CHN": "CHINA", "COL": "COLOMBIA", "CUB": "CUBA", "CZE": "CZECH REPUBLIC",
        "DNK": "DENMARK", "EGY": "EGYPT", "EST": "ESTONIA", "ETH": "ETHIOPIA",
        "FIN": "FINLAND", "FRA": "FRANCE", "GEO": "GEORGIA", "DEU": "GERMANY",
        "GRC": "GREECE", "HUN": "HUNGARY", "IND": "INDIA", "IDN": "INDONESIA",
        "IRN": "IRAN", "IRQ": "IRAQ", "IRL": "IRELAND", "ISR": "ISRAEL",
        "ITA": "ITALY", "JPN": "JAPAN", "JOR": "JORDAN", "KAZ": "KAZAKHSTAN",
        "KEN": "KENYA", "PRK": "NORTH KOREA", "KOR": "SOUTH KOREA", "KWT": "KUWAIT",
        "LBN": "LEBANON", "LBY": "LIBYA", "LTU": "LITHUANIA", "MYS": "MALAYSIA",
        "MEX": "MEXICO", "MAR": "MOROCCO", "MMR": "MYANMAR", "NLD": "NETHERLANDS",
        "NZL": "NEW ZEALAND", "NGA": "NIGERIA", "NOR": "NORWAY", "PAK": "PAKISTAN",
        "PSE": "PALESTINE", "PHL": "PHILIPPINES", "POL": "POLAND", "PRT": "PORTUGAL",
        "QAT": "QATAR", "ROU": "ROMANIA", "RUS": "RUSSIA", "SAU": "SAUDI ARABIA",
        "SRB": "SERBIA", "SGP": "SINGAPORE", "ZAF": "SOUTH AFRICA", "ESP": "SPAIN",
        "LKA": "SRI LANKA", "SDN": "SUDAN", "SWE": "SWEDEN", "CHE": "SWITZERLAND",
        "SYR": "SYRIA", "TWN": "TAIWAN", "THA": "THAILAND", "TUR": "TURKEY",
        "UKR": "UKRAINE", "ARE": "UNITED ARAB EMIRATES", "GBR": "UNITED KINGDOM",
        "USA": "UNITED STATES", "VEN": "VENEZUELA", "VNM": "VIETNAM", "YEM": "YEMEN",
    }

    COUNTRY_ALIASES: Dict[str, str] = {
        "UNITED STATES OF AMERICA": "USA",
        "US": "USA",
        "U.S.": "USA",
        "UK": "GBR",
        "BRITAIN": "GBR",
        "GREAT BRITAIN": "GBR",
        "RUSSIAN FEDERATION": "RUS",
        "PEOPLES REPUBLIC OF CHINA": "CHN",
        "REPUBLIC OF KOREA": "KOR",
        "DEMOCRATIC PEOPLES REPUBLIC OF KOREA": "PRK",
    }

    def __init__(self):
        self.graph = nx.MultiDiGraph()
        self.total_events_ingested: int = 0

        # Reverse lookup: normalized country name -> 3-letter CountryCode
        self.name_to_country_code: Dict[str, str] = {
            name: code for code, name in self.CAMEO_COUNTRIES.items()
        }
        self.name_to_country_code.update(self.COUNTRY_ALIASES)

    @staticmethod
    def _clean_str(val: Any) -> str:
        """Normalizes string inputs and filters out NaN/null placeholders."""
        if pd.isna(val):
            return ""
        s = str(val).strip().upper()
        if s in {"", "NAN", "NONE", "NULL", "UNSPECIFIED ACTOR", "UNSPECIFIED TARGET", "UNK"}:
            return ""
        return re.sub(r"\s+", " ", s)

    @staticmethod
    def _normalize_date(date_val: Any) -> str:
        """Converts YYYYMMDD or ISO date inputs into 'YYYY-MM-DD'."""
        s = str(date_val).strip().replace(".0", "")
        if len(s) == 8 and s.isdigit():
            return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
        return pd.to_datetime(s).strftime("%Y-%m-%d")

    def _is_country_level_actor(
        self, actor_name: str, country_code: str, node_type_hint: str = ""
    ) -> bool:
        """Determines whether an actor record represents a Country node or an Entity node."""
        if node_type_hint == "COUNTRY":
            return True
        if node_type_hint in {"SUBNATIONALENTITY", "ENTITY"}:
            return False

        if not actor_name and country_code:
            return True

        if actor_name:
            if country_code and actor_name == country_code:
                return True
            if country_code and self.CAMEO_COUNTRIES.get(country_code) == actor_name:
                return True
            mapped_code = self.name_to_country_code.get(actor_name)
            if mapped_code and (not country_code or mapped_code == country_code):
                return True

        return False

    def _upsert_actor_node(
        self,
        actor_name: str,
        country_code: str,
        node_type_hint: str = "",
        actor_type_code: str = "",
        known_group_code: str = "",
    ) -> Optional[str]:
        """Registers a Country node (keyed by CountryCode) or an Entity node

        (keyed by normalized ActorName) and creates (Entity)-[:AFFILIATED_WITH]->(Country).
        """
        actor_name = self._clean_str(actor_name)
        country_code = self._clean_str(country_code)
        node_type_hint = self._clean_str(node_type_hint)
        actor_type_code = self._clean_str(actor_type_code)
        known_group_code = self._clean_str(known_group_code)

        if not actor_name and not country_code:
            return None

        # 1. Country Node Resolution
        if self._is_country_level_actor(actor_name, country_code, node_type_hint) and not known_group_code:
            canonical_cc = country_code or self.name_to_country_code.get(actor_name, actor_name)
            country_display = self.CAMEO_COUNTRIES.get(canonical_cc, actor_name or canonical_cc)
            if not self.graph.has_node(canonical_cc):
                self.graph.add_node(
                    canonical_cc,
                    node_type="Country",
                    country_code=canonical_cc,
                    name=country_display,
                )
            return canonical_cc

        # 2. Sub-National / Leader / Organization Entity Node Resolution (keyed by normalized ActorName)
        entity_id = actor_name if actor_name else f"ENTITY_{known_group_code or country_code}"
        if not self.graph.has_node(entity_id):
            self.graph.add_node(
                entity_id,
                node_type="Entity",
                name=entity_id,
                country_code=country_code or None,
                actor_type=actor_type_code or None,
                known_group_code=known_group_code or None,
            )
        else:
            # Enrich country_code if previously missing
            if country_code and not self.graph.nodes[entity_id].get("country_code"):
                self.graph.nodes[entity_id]["country_code"] = country_code

        # 3. Ensure parent Country node and structural (Entity)-[:AFFILIATED_WITH]->(Country) edge exist
        if country_code:
            if not self.graph.has_node(country_code):
                self.graph.add_node(
                    country_code,
                    node_type="Country",
                    country_code=country_code,
                    name=self.CAMEO_COUNTRIES.get(country_code, country_code),
                )
            if not self.graph.has_edge(entity_id, country_code, key="AFFILIATED_WITH"):
                self.graph.add_edge(
                    entity_id,
                    country_code,
                    key="AFFILIATED_WITH",
                    edge_type="AFFILIATED_WITH",
                    relation="AFFILIATED_WITH",
                )

        return entity_id

    def add_batch(self, df_batch: pd.DataFrame) -> None:
        """Incrementally adds a chronological batch of GDELT events to the MultiDiGraph."""
        if df_batch.empty:
            return

        added_in_batch = 0
        for _, row in df_batch.iterrows():
            actor1_id = self._upsert_actor_node(
                actor_name=row.get("Actor1Name", ""),
                country_code=row.get("Actor1CountryCode", ""),
                node_type_hint=row.get("Actor1_NodeType", ""),
                actor_type_code=row.get("Actor1Type1Code", ""),
                known_group_code=row.get("Actor1KnownGroupCode", ""),
            )
            actor2_id = self._upsert_actor_node(
                actor_name=row.get("Actor2Name", ""),
                country_code=row.get("Actor2CountryCode", ""),
                node_type_hint=row.get("Actor2_NodeType", ""),
                actor_type_code=row.get("Actor2Type1Code", ""),
                known_group_code=row.get("Actor2KnownGroupCode", ""),
            )

            if not actor1_id or not actor2_id:
                continue

            event_id = int(row["GlobalEventID"])
            iso_day = self._normalize_date(row["Day"])

            quad_class = (
                int(row["QuadClass"]) if pd.notna(row.get("QuadClass")) else None
            )
            quad_desc = self._clean_str(row.get("QuadClassDescription", "")) or (
                self.QUAD_CLASS_LABELS.get(quad_class, "Unknown")
            )
            goldstein = (
                float(row["GoldsteinScale"])
                if pd.notna(row.get("GoldsteinScale"))
                else 0.0
            )
            avg_tone = (
                float(row["AvgTone"]) if pd.notna(row.get("AvgTone")) else 0.0
            )
            num_mentions = (
                int(row["NumMentions"]) if pd.notna(row.get("NumMentions")) else 1
            )
            is_root = (
                int(row["IsRootEvent"]) if pd.notna(row.get("IsRootEvent")) else 0
            )
            event_weight = float(
                row.get(
                    "event_weight",
                    np.log1p(max(num_mentions, 0)) * (1.5 if is_root == 1 else 1.0),
                )
            )

            self.graph.add_edge(
                actor1_id,
                actor2_id,
                key=event_id,
                edge_type="EVENT",
                global_event_id=event_id,
                day=iso_day,
                event_code=str(row.get("EventCode", "")),
                event_description=str(row.get("EventDescription", "")),
                event_root_description=str(row.get("EventRootDescription", "")),
                quad_class=quad_class,
                quad_class_description=quad_desc,
                goldstein_scale=goldstein,
                avg_tone=avg_tone,
                num_mentions=num_mentions,
                is_root_event=is_root,
                event_weight=event_weight,
                embedding_text=str(row.get("EmbeddingText", "")),
                source_url=str(row.get("SOURCEURL", "")) if pd.notna(row.get("SOURCEURL")) else None,
            )
            added_in_batch += 1

        self.total_events_ingested += added_in_batch
        print(
            f"[GraphMemory] Added {added_in_batch} event edges. "
            f"Nodes: {self.graph.number_of_nodes()} | Total Edges: {self.graph.number_of_edges()}"
        )

    def _resolve_actor_and_affiliates(
        self, actor_query: str, include_subnational: bool = True
    ) -> Set[str]:
        """Resolves a country code, country name, or entity name into the target node ID(s).

        If the resolved node is a Country and include_subnational=True, includes all
        Entity nodes with (Entity)-[:AFFILIATED_WITH]->(Country).
        """
        q = self._clean_str(actor_query)
        if not q:
            return set()

        # Map country names (e.g., "UNITED STATES") to CountryCode ("USA") if applicable
        if not self.graph.has_node(q) and q in self.name_to_country_code:
            q = self.name_to_country_code[q]

        if not self.graph.has_node(q):
            return set()

        resolved_nodes: Set[str] = {q}
        node_type = self.graph.nodes[q].get("node_type")

        if node_type == "Country" and include_subnational:
            for predecessor, _, edge_data in self.graph.in_edges(q, data=True):
                if edge_data.get("edge_type") == "AFFILIATED_WITH":
                    resolved_nodes.add(predecessor)

        return resolved_nodes

    # =========================================================================
    # BASELINE QUERY FUNCTIONS
    # =========================================================================

    def get_events_in_window(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        quad_class: Optional[Union[int, str]] = None,
        bidirectional: bool = True,
    ) -> pd.DataFrame:
        """Returns chronologically sorted events between two actors/countries

        (including sub-national entities affiliated with those countries) within [start_date, end_date].
        """
        start_iso = self._normalize_date(start_date)
        end_iso = self._normalize_date(end_date)

        actor1_set = self._resolve_actor_and_affiliates(actor1, include_subnational=True)
        actor2_set = self._resolve_actor_and_affiliates(actor2, include_subnational=True)

        if not actor1_set or not actor2_set:
            return pd.DataFrame()

        # Normalize optional quad_class filter (accepts int 1..4 or description string)
        quad_filter_int: Optional[int] = None
        quad_filter_str: Optional[str] = None
        if quad_class is not None:
            if isinstance(quad_class, int) or str(quad_class).isdigit():
                quad_filter_int = int(quad_class)
            else:
                quad_filter_str = self._clean_str(quad_class)

        matched_events: List[Dict[str, Any]] = []

        # Collect directed pairs to inspect
        candidate_sources = actor1_set | (actor2_set if bidirectional else set())
        for u in candidate_sources:
            for _, v, key, data in self.graph.out_edges(u, keys=True, data=True):
                if data.get("edge_type") != "EVENT":
                    continue

                is_forward = (u in actor1_set) and (v in actor2_set)
                is_reverse = bidirectional and (u in actor2_set) and (v in actor1_set)
                if not (is_forward or is_reverse):
                    continue

                day = data.get("day", "")
                if not (start_iso <= day <= end_iso):
                    continue

                if quad_filter_int is not None and data.get("quad_class") != quad_filter_int:
                    continue
                if (
                    quad_filter_str is not None
                    and self._clean_str(data.get("quad_class_description", "")) != quad_filter_str
                ):
                    continue

                matched_events.append({
                    "global_event_id": data.get("global_event_id", key),
                    "day": day,
                    "actor1_id": u,
                    "actor1_type": self.graph.nodes[u].get("node_type"),
                    "actor1_country": self.graph.nodes[u].get("country_code"),
                    "actor2_id": v,
                    "actor2_type": self.graph.nodes[v].get("node_type"),
                    "actor2_country": self.graph.nodes[v].get("country_code"),
                    "event_code": data.get("event_code"),
                    "event_description": data.get("event_description"),
                    "event_root_description": data.get("event_root_description"),
                    "quad_class": data.get("quad_class"),
                    "quad_class_description": data.get("quad_class_description"),
                    "goldstein_scale": data.get("goldstein_scale"),
                    "avg_tone": data.get("avg_tone"),
                    "num_mentions": data.get("num_mentions"),
                    "is_root_event": data.get("is_root_event"),
                    "event_weight": data.get("event_weight"),
                    "embedding_text": data.get("embedding_text"),
                })

        if not matched_events:
            return pd.DataFrame()

        events_df = pd.DataFrame(matched_events)
        events_df = events_df.sort_values(
            by=["day", "global_event_id"], ascending=[True, True]
        ).reset_index(drop=True)
        return events_df

    def get_dyad_metrics(
        self,
        actor1: str,
        actor2: str,
        start_date: str,
        end_date: str,
        bidirectional: bool = True,
    ) -> Dict[str, Any]:
        """Computes event count, mean GoldsteinScale, Goldstein volatility (std dev),

        mean AvgTone, and QuadClass distribution for a dyad in [start_date, end_date].
        """
        events_df = self.get_events_in_window(
            actor1=actor1,
            actor2=actor2,
            start_date=start_date,
            end_date=end_date,
            bidirectional=bidirectional,
        )

        if events_df.empty:
            return {
                "actor1": actor1,
                "actor2": actor2,
                "start_date": self._normalize_date(start_date),
                "end_date": self._normalize_date(end_date),
                "event_count": 0,
                "mean_goldstein": None,
                "weighted_mean_goldstein": None,
                "goldstein_volatility": None,
                "mean_avg_tone": None,
                "quad_class_distribution": {},
            }

        goldstein_vals = events_df["goldstein_scale"].astype(float)
        tone_vals = events_df["avg_tone"].astype(float)
        mention_weights = np.log1p(events_df["num_mentions"].astype(float).clip(lower=0.0))

        # Sample standard deviation (ddof=1) when >= 2 events, else 0.0
        volatility = (
            float(goldstein_vals.std(ddof=1)) if len(goldstein_vals) > 1 else 0.0
        )
        weighted_goldstein = (
            float(np.average(goldstein_vals, weights=mention_weights))
            if mention_weights.sum() > 0
            else float(goldstein_vals.mean())
        )

        # QuadClass counts and percentage share
        qc_counts = events_df["quad_class_description"].value_counts().to_dict()
        total = len(events_df)
        qc_distribution = {
            label: {
                "count": int(count),
                "share": round(count / total, 4),
            }
            for label, count in qc_counts.items()
        }

        return {
            "actor1": actor1,
            "actor2": actor2,
            "start_date": self._normalize_date(start_date),
            "end_date": self._normalize_date(end_date),
            "event_count": int(total),
            "mean_goldstein": round(float(goldstein_vals.mean()), 4),
            "weighted_mean_goldstein": round(weighted_goldstein, 4),
            "goldstein_volatility": round(volatility, 4),
            "mean_avg_tone": round(float(tone_vals.mean()), 4),
            "quad_class_distribution": qc_distribution,
        }

    def get_multi_hop_allies(
        self,
        country_code: str,
        start_date: str,
        end_date: str,
        min_goldstein: float = 3.0,
    ) -> pd.DataFrame:
        """Finds 2-hop cooperative interactions between sub-national entities of `country_code`

        and third-party countries/entities during [start_date, end_date]:
            Hop 1: (Country: country_code) <--[:AFFILIATED_WITH]-- (SubNational Entity)
            Hop 2: (SubNational Entity) <--[Cooperative Event (Goldstein >= min_goldstein)]--> (Third-Party Actor)
        """
        start_iso = self._normalize_date(start_date)
        end_iso = self._normalize_date(end_date)
        cc = self._clean_str(country_code)
        if not self.graph.has_node(cc) and cc in self.name_to_country_code:
            cc = self.name_to_country_code[cc]

        if not self.graph.has_node(cc):
            return pd.DataFrame()

        # Hop 1: Gather all sub-national Entity nodes affiliated with `country_code`
        subnational_entities: Set[str] = {
            u
            for u, _, edge_data in self.graph.in_edges(cc, data=True)
            if edge_data.get("edge_type") == "AFFILIATED_WITH"
        }
        if not subnational_entities:
            return pd.DataFrame()

        domestic_nodes = subnational_entities | {cc}
        cooperative_paths: List[Dict[str, Any]] = []
        seen_event_ids: Set[int] = set()

        # Hop 2: Traverse cooperative event edges between sub-national entities and external actors
        for sub_entity in subnational_entities:
            # Outgoing events initiated by sub_entity
            for _, partner, key, data in self.graph.out_edges(sub_entity, keys=True, data=True):
                if data.get("edge_type") != "EVENT" or partner in domestic_nodes:
                    continue
                day = data.get("day", "")
                goldstein = float(data.get("goldstein_scale", 0.0))
                if start_iso <= day <= end_iso and goldstein >= min_goldstein:
                    event_id = int(data.get("global_event_id", key))
                    if event_id not in seen_event_ids:
                        seen_event_ids.add(event_id)
                        partner_node = self.graph.nodes[partner]
                        cooperative_paths.append({
                            "global_event_id": event_id,
                            "day": day,
                            "home_country": cc,
                            "subnational_entity": sub_entity,
                            "direction": "INITIATED_BY_SUBNATIONAL",
                            "third_party_actor": partner,
                            "third_party_node_type": partner_node.get("node_type"),
                            "third_party_country": partner_node.get("country_code"),
                            "event_description": data.get("event_description"),
                            "quad_class_description": data.get("quad_class_description"),
                            "goldstein_scale": goldstein,
                            "avg_tone": data.get("avg_tone"),
                            "num_mentions": data.get("num_mentions"),
                        })

            # Incoming events targeting sub_entity from external actors
            for partner, _, key, data in self.graph.in_edges(sub_entity, keys=True, data=True):
                if data.get("edge_type") != "EVENT" or partner in domestic_nodes:
                    continue
                day = data.get("day", "")
                goldstein = float(data.get("goldstein_scale", 0.0))
                if start_iso <= day <= end_iso and goldstein >= min_goldstein:
                    event_id = int(data.get("global_event_id", key))
                    if event_id not in seen_event_ids:
                        seen_event_ids.add(event_id)
                        partner_node = self.graph.nodes[partner]
                        cooperative_paths.append({
                            "global_event_id": event_id,
                            "day": day,
                            "home_country": cc,
                            "subnational_entity": sub_entity,
                            "direction": "TARGETED_AT_SUBNATIONAL",
                            "third_party_actor": partner,
                            "third_party_node_type": partner_node.get("node_type"),
                            "third_party_country": partner_node.get("country_code"),
                            "event_description": data.get("event_description"),
                            "quad_class_description": data.get("quad_class_description"),
                            "goldstein_scale": goldstein,
                            "avg_tone": data.get("avg_tone"),
                            "num_mentions": data.get("num_mentions"),
                        })

        if not cooperative_paths:
            return pd.DataFrame()

        allies_df = pd.DataFrame(cooperative_paths)
        allies_df = allies_df.sort_values(
            by=["goldstein_scale", "day"], ascending=[False, True]
        ).reset_index(drop=True)
        return allies_df