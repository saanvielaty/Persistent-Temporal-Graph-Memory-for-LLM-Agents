"""GDELT event-node temporal memory; no agent or notebook dependencies."""
from pathlib import Path
import json, re
from bisect import bisect_left, bisect_right
from collections import defaultdict, Counter
from datetime import datetime
import numpy as np
import pandas as pd
import networkx as nx

INCLUDE_SUBNATIONAL = False
ALLOWED_COUNTRIES = {'USA', 'CAN', 'CHN'}
ALLOWED_YEARS = {2022, 2023, 2024}
RESTRICT_TO_STUDY_DYADS = True
DEMO_IF_MISSING = False  # Real dataset required for this validated research notebook
COUNTRY_NAMES = {'USA': 'UNITED STATES', 'CAN': 'CANADA', 'CHN': 'CHINA'}
QUAD_LABELS = {1:'Verbal Cooperation', 2:'Material Cooperation', 3:'Verbal Conflict', 4:'Material Conflict'}

def day_iso(value):
    if pd.isna(value): raise ValueError('Missing Day')
    value = str(value).strip().removesuffix('.0')
    if re.fullmatch(r'\d{8}', value):
        return datetime.strptime(value, '%Y%m%d').date().isoformat()
    return pd.to_datetime(value, errors='raise').date().isoformat()

def cleaned_string(value):
    return '' if pd.isna(value) else str(value).strip()

def country_code(value):
    s=cleaned_string(value).upper()
    return {'US':'USA','UNITED STATES':'USA','UNITED STATES OF AMERICA':'USA',
            'CA':'CAN','CANADA':'CAN','CN':'CHN','CHINA':'CHN'}.get(s,s)

def prepare_events(raw):
    required = {'GlobalEventID','Day'}
    missing=required-set(raw.columns)
    if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
    df=raw.copy()
    df['day']=df['Day'].map(day_iso)
    df['event_id']=pd.to_numeric(df['GlobalEventID'],errors='raise').astype('int64')
    for p in ('Actor1','Actor2'):
        c=f'{p}CountryCode'
        affiliated=f'{p}_AffiliatedCountry'
        if c not in df and affiliated not in df: raise ValueError(f'Need {c} or {affiliated}')
        vals=df[c] if c in df else pd.Series('',index=df.index)
        if affiliated in df:
            vals=vals.where(vals.notna() & vals.astype(str).str.strip().ne(''),df[affiliated])
        df[f'{p}_country']=vals.map(country_code)
    scope=(df['day'].str[:4].astype(int).isin(ALLOWED_YEARS)
           & df['Actor1_country'].isin(ALLOWED_COUNTRIES)
           & df['Actor2_country'].isin(ALLOWED_COUNTRIES))
    if RESTRICT_TO_STUDY_DYADS:
        scope &= ((df['Actor1_country'].eq('USA') & df['Actor2_country'].isin({'CAN','CHN'})) |
                  (df['Actor2_country'].eq('USA') & df['Actor1_country'].isin({'CAN','CHN'})))
    df=df.loc[scope].copy().sort_values(['day','event_id'],kind='stable')
    duplicates=df[df.duplicated('event_id',keep=False)]
    if not duplicates.empty:
        for eid, g in duplicates.groupby('event_id'):
            if g[['day','Actor1_country','Actor2_country']].drop_duplicates().shape[0]>1:
                raise ValueError(f'Conflicting duplicate GlobalEventID={eid}')
        print(f'Dropping {df.duplicated("event_id").sum()} duplicate GlobalEventID rows.')
        df=df.drop_duplicates('event_id',keep='first')
    return df.reset_index(drop=True)

class EventNodeTemporalGraphMemory:
    EVENT_FIELDS={
        'EventCode':'event_code','EventDescription':'event_description',
        'EventRootCode':'event_root_code','EventRootDescription':'event_root_description',
        'EventBaseCode':'event_base_code','EventBaseDescription':'event_base_description',
        'QuadClass':'quad_class',
        'QuadClassDescription':'quad_class_description','GoldsteinScale':'goldstein_scale',
        'AvgTone':'avg_tone','NumMentions':'num_mentions',
        'NumSources':'num_sources','NumArticles':'num_articles','IsRootEvent':'is_root_event',
        'EmbeddingText':'embedding_text','SOURCEURL':'source_url',
        'Dyad':'dyad','event_weight':'event_weight'
    }
    def __init__(self, include_subnational=False):
        self.graph=nx.DiGraph()
        self.metadata={}
        self.include_subnational=include_subnational
        self.date_to_event_ids=defaultdict(list)
        self.sorted_dates=[]
        self.dyad_to_event_ids=defaultdict(set)
        self.event_id_to_node={}

    @staticmethod
    def _node_for_event(event_id): return f'event:{int(event_id)}'
    @staticmethod
    def _node_for_country(code): return f'country:{code}'

    def _actor(self, row, prefix):
        cc=row[f'{prefix}_country']
        country_id=self._node_for_country(cc)
        self.graph.add_node(country_id, node_type='Entity',entity_kind='Country',
                            name=COUNTRY_NAMES.get(cc,cc),country_code=cc)
        if not self.include_subnational:
            return country_id
        canonical=cleaned_string(row.get(f'{prefix}_CanonicalID',''))
        actor_type=cleaned_string(row.get(f'{prefix}_NodeType','')).lower()
        actor_name=cleaned_string(row.get(f'{prefix}Name',''))
        is_country=actor_type=='country' or canonical.upper()==cc or actor_name.upper() in {cc,COUNTRY_NAMES.get(cc,'')}
        if is_country or not (canonical or actor_name):return country_id
        token=canonical or actor_name.upper()
        node_id=f'subentity:{cc}:{token}'
        self.graph.add_node(node_id,node_type='Entity',entity_kind='SubNationalEntity',
                            name=actor_name or token,country_code=cc,canonical_id=canonical or None)
        self.graph.add_edge(node_id,country_id,edge_type='AFFILIATED_WITH')
        return node_id

    def add_batch(self, df):
        added=0
        for _,row in df.sort_values(['day','event_id']).iterrows():
            eid=int(row['event_id']); enode=self._node_for_event(eid)
            if enode in self.graph:
                old=self.graph.nodes[enode]
                if (old['day'],old['actor1_country'],old['actor2_country']) != (row['day'],row['Actor1_country'],row['Actor2_country']):
                    raise ValueError(f'Conflicting event ID {eid} between batches')
                continue
            a=self._actor(row,'Actor1'); b=self._actor(row,'Actor2')
            attrs={}
            for field,out in self.EVENT_FIELDS.items():
                val=row.get(field)
                if pd.isna(val) if np.isscalar(val) else False: val=None
                if isinstance(val,np.generic):val=val.item()
                attrs[out]=val
            for field in ('quad_class','is_root_event','num_mentions','num_sources','num_articles'):
                if attrs[field] is not None and cleaned_string(attrs[field]):
                    attrs[field]=int(float(attrs[field]))

            # The provided CSV stores CAMEO codes as integers, dropping leading zeroes.
            # Restore canonical widths for semantic retrieval (e.g. 37 -> '037').
            for field, width in [('event_code', 3), ('event_base_code', 3), ('event_root_code', 2)]:
                value = attrs.get(field)
                if value is not None and cleaned_string(value):
                    attrs[field] = str(int(float(value))).zfill(width)
            for field in ('goldstein_scale','avg_tone','event_weight'):
                if attrs[field] is not None and cleaned_string(attrs[field]):
                    attrs[field]=float(attrs[field])
            if attrs['event_weight'] is None:
                attrs['event_weight']=float(np.log1p(max(attrs['num_mentions'] or 0,0)) *
                                            (1.5 if attrs['is_root_event']==1 else 1.0))
            if not attrs['quad_class_description'] and attrs['quad_class'] in QUAD_LABELS:
                attrs['quad_class_description']=QUAD_LABELS[attrs['quad_class']]
            attrs.update(node_type='Event',global_event_id=eid,day=row['day'],
                         actor1_id=a,actor2_id=b,actor1_country=row['Actor1_country'],
                         actor2_country=row['Actor2_country'])
            self.graph.add_node(enode,**attrs)
            self.graph.add_edge(a,enode,edge_type='SOURCE_OF')
            self.graph.add_edge(enode,b,edge_type='TARGETS')
            self.date_to_event_ids[row['day']].append(eid)
            self.dyad_to_event_ids[frozenset((row['Actor1_country'],row['Actor2_country']))].add(eid)
            self.event_id_to_node[eid]=enode
            added+=1
        self.sorted_dates=sorted(self.date_to_event_ids)
        return added

    def event_ids_in_window(self,start_date,end_date):
        start,end=day_iso(start_date),day_iso(end_date)
        if start>end:raise ValueError('start_date is after end_date')
        left=bisect_left(self.sorted_dates,start)
        right=bisect_right(self.sorted_dates,end)
        return [eid for day in self.sorted_dates[left:right]
                for eid in self.date_to_event_ids[day]]

    def get_events_in_window(self,actor1,actor2,start_date,end_date,bidirectional=True,quad_class=None):
        a,b=country_code(actor1),country_code(actor2)
        candidate=self.dyad_to_event_ids.get(frozenset((a,b)),set())
        ids=set(self.event_ids_in_window(start_date,end_date)) & candidate
        records=[]
        for eid in ids:
            d=self.graph.nodes[self.event_id_to_node[eid]]
            if not bidirectional and (d['actor1_country'],d['actor2_country']) != (a,b):continue
            if quad_class is not None:
                if str(quad_class).isdigit() and d['quad_class'] != int(quad_class):continue
                if not str(quad_class).isdigit() and str(d['quad_class_description']).lower()!=str(quad_class).lower():continue
            records.append(dict(d))
        return pd.DataFrame(records).sort_values(['day','global_event_id']).reset_index(drop=True) if records else pd.DataFrame(
            columns=['global_event_id','day','actor1_country','actor2_country','event_description','goldstein_scale','quad_class'])

    def get_dyad_metrics(self, actor1,actor2,start_date,end_date,bidirectional=True):
        events=self.get_events_in_window(actor1,actor2,start_date,end_date,bidirectional)
        vals=pd.to_numeric(events.get('goldstein_scale',pd.Series(dtype=float)),errors='coerce').dropna()
        tones=pd.to_numeric(events.get('avg_tone',pd.Series(dtype=float)),errors='coerce').dropna()
        return {
            'actor1': country_code(actor1),
            'actor2': country_code(actor2),
            'start_date': day_iso(start_date),
            'end_date': day_iso(end_date),
            'event_count': len(events),
            'mean_goldstein': float(vals.mean()) if len(vals) else None,
            'goldstein_variance': float(vals.var(ddof=0)) if len(vals) else None,
            'goldstein_volatility_std': float(vals.std(ddof=0)) if len(vals) else None,
            'mean_avg_tone': float(tones.mean()) if len(tones) else None,
            'quad_class_counts': {
                str(int(k)): int(v)
                for k, v in events['quad_class'].value_counts().items()
            } if 'quad_class' in events else {}
        }

    def summary(self):
        types=Counter(d.get('node_type') for _,d in self.graph.nodes(data=True))
        edges=Counter(d.get('edge_type') for *_,d in self.graph.edges(data=True))
        return {'nodes':self.graph.number_of_nodes(),'edges':self.graph.number_of_edges(),
                'node_types':dict(types),'edge_types':dict(edges),
                'events':len(self.event_id_to_node),'unique_dates':len(self.sorted_dates),
                'min_date':self.sorted_dates[0] if self.sorted_dates else None,
                'max_date':self.sorted_dates[-1] if self.sorted_dates else None}

    def validate(self):
        assert len(self.event_id_to_node)==len(self.graph.nodes) - sum(1 for _,d in self.graph.nodes(data=True) if d.get('node_type')=='Entity')
        assert self.sorted_dates==sorted(self.date_to_event_ids)
        assert sum(map(len,self.date_to_event_ids.values()))==len(self.event_id_to_node)
        for eid,node in self.event_id_to_node.items():
            d=self.graph.nodes[node]
            assert d['node_type']=='Event' and d['global_event_id']==eid
            assert self.graph.has_edge(d['actor1_id'],node)
            assert self.graph[d['actor1_id']][node]['edge_type']=='SOURCE_OF'
            assert self.graph.has_edge(node,d['actor2_id'])
            assert self.graph[node][d['actor2_id']]['edge_type']=='TARGETS'
            assert eid in self.date_to_event_ids[d['day']]
            assert eid in self.dyad_to_event_ids[frozenset((d['actor1_country'],d['actor2_country']))]
        return True

    def _check_scope(self, actor1, actor2, start_date, end_date):
        a, b = country_code(actor1), country_code(actor2)
        start, end = day_iso(start_date), day_iso(end_date)
        if start > end:
            raise ValueError("start_date is after end_date")
        if frozenset((a, b)) not in {frozenset(("USA", "CAN")), frozenset(("USA", "CHN"))}:
            raise ValueError("Supported dyads: USA-CAN and USA-CHN, either direction.")
        if end < "2022-01-01" or start > "2024-12-31":
            raise ValueError(
                "Requested dates are entirely outside the study period (2022-01-01 to 2024-12-31). "
                "The dataset does not cover this period."
            )
    
        start = max(start, "2022-01-01")
        end = min(end, "2024-12-31")
        return a, b, start, end

    def retrieve_events(self, actor1, actor2, start_date, end_date,
                        bidirectional=True, quad_class=None, limit=20, offset=0):
        """Return bounded JSON-compatible observations in chronological order."""
        a, b, start, end = self._check_scope(actor1, actor2, start_date, end_date)
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer (values above 100 are capped at 100)")
        limit = min(limit, 100)
        if type(offset) is not int or offset < 0:
            raise ValueError("offset must be a nonnegative integer")
        if type(bidirectional) is not bool:
            raise ValueError("bidirectional must be a boolean")
        if quad_class is not None and str(quad_class).lower() not in (
            {"1", "2", "3", "4"} | {v.lower() for v in QUAD_LABELS.values()}
        ):
            raise ValueError("quad_class must be a code 1–4 or a QuadClass label")
        events = self.get_events_in_window(a, b, start, end, bidirectional, quad_class)
        records = json.loads(events.iloc[offset:offset+limit].to_json(orient="records", double_precision=15))
        next_offset = offset + len(records) if offset + len(records) < len(events) else None
        return {"actor1": a, "actor2": b, "start_date": start, "end_date": end,
                "bidirectional": bidirectional, "quad_class": quad_class,
                "total_events": len(events), "returned_events": len(records),
                "offset": offset, "limit": limit,
                "next_offset": next_offset,
                "has_more": next_offset is not None,   # CHANGED: explicit flag
                "events": records, "is_synthetic_demo": self.metadata.get("is_synthetic_demo"),
                "note": "GDELT coded observations in the selected subset; zero results do not establish absence of real-world events."}

    def event_details(self, event_id):
        """Return one observation by GlobalEventID, or None if absent."""
        node = self.event_id_to_node.get(int(event_id))
        return None if node is None else _json_safe(dict(self.graph.nodes[node]))

    def retrieve_metrics(self, actor1, actor2, start_date, end_date, bidirectional=True):
        """Return aggregate metrics for a supported dyad and inclusive window."""
        a, b, start, end = self._check_scope(actor1, actor2, start_date, end_date)
        if type(bidirectional) is not bool:
            raise ValueError("bidirectional must be a boolean")
        result = self.get_dyad_metrics(a, b, start, end, bidirectional)
        return _json_safe(dict(result, bidirectional=bidirectional,
                               is_synthetic_demo=self.metadata.get("is_synthetic_demo"),
                               note="Event-level signals, not ground-truth diplomatic relationship labels."))

    def save(self, path):
        """Export the full graph as versioned JSON; indices are rebuilt on load."""
        self.validate()
        payload = {"schema_version": 1, "include_subnational": self.include_subnational,
                   "metadata": self.metadata,
                   "nodes": [[node, attrs] for node, attrs in self.graph.nodes(data=True)],
                   "edges": [[a, b, attrs] for a, b, attrs in self.graph.edges(data=True)]}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path):
        """Load a versioned JSON snapshot without executing a notebook or pickle."""
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported graph snapshot schema")
        obj = cls(include_subnational=payload["include_subnational"])
        obj.metadata = payload["metadata"]
        for node, attrs in payload["nodes"]:
            if node in obj.graph:
                raise ValueError(f"Duplicate node: {node}")
            obj.graph.add_node(node, **attrs)
        for a, b, attrs in payload["edges"]:
            if a not in obj.graph or b not in obj.graph or obj.graph.has_edge(a, b):
                raise ValueError("Invalid or duplicate edge")
            obj.graph.add_edge(a, b, **attrs)
        events = sorted(((node, d) for node, d in obj.graph.nodes(data=True)
                         if d.get("node_type") == "Event"),
                        key=lambda item: (item[1]["day"], item[1]["global_event_id"]))
        for node, d in events:
            eid = d["global_event_id"]
            if eid in obj.event_id_to_node or node != obj._node_for_event(eid):
                raise ValueError("Invalid or duplicate GlobalEventID")
            obj.event_id_to_node[eid] = node
            obj.date_to_event_ids[d["day"]].append(eid)
            obj.dyad_to_event_ids[frozenset((d["actor1_country"], d["actor2_country"]))].add(eid)
        obj.sorted_dates = sorted(obj.date_to_event_ids)
        obj.validate()
        return obj


def _json_safe(value):
    """Normalize NumPy/pandas scalars and nonfinite numbers for strict JSON."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return value
