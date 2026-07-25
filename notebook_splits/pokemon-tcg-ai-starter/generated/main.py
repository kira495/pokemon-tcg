# Official Submission main.py
# Auto-generated from the starter notebook

import os
import numpy as np
from cg.game import battle_start, battle_finish, battle_select
from cg.api  import to_observation_class, OptionType, SelectType, SelectContext

# Deck list defined for the submission
DECK = [336]*4 + [1205]*4 + [1227]*4 + [1235]*4 + [1182]*2 + [1198]*2 + [1121]*4 + [1123]*4 + [1122]*4 + [1158]*1 + [1097]*2 + [1118]*2 + [1140]*3 + [1116]*3 + [1139]*3 + [8]*14

def get_option_type_name(v):
    return v.name if hasattr(v, 'name') else str(v)

def get_select_type_name(v):
    return v.name if hasattr(v, 'name') else str(v)

def get_select_context_name(v):
    return v.name if hasattr(v, 'name') else str(v)

def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(DECK)
    sel = obs.select
    opts = sel.option
    sel_type = get_select_type_name(sel.type)
    sel_context = get_select_context_name(sel.context)
    
    if sel_type == 'YES_NO':
        for i, o in enumerate(opts):
            if get_option_type_name(o.type) == 'YES':
                return [i]
        return [0]
    if sel_context == 'SETUP_ACTIVE_POKEMON':
        return [0]
    if sel_context == 'SETUP_BENCH_POKEMON':
        return list(range(min(sel.maxCount, len(opts))))
    if sel_type == 'MAIN':
        atk_opts = [i for i, o in enumerate(opts) if get_option_type_name(o.type) == 'ATTACK']
        attach_opts = [i for i, o in enumerate(opts) if get_option_type_name(o.type) == 'ATTACH']
        play_opts = [i for i, o in enumerate(opts) if get_option_type_name(o.type) == 'PLAY']
        end_opt = next((i for i, o in enumerate(opts) if get_option_type_name(o.type) == 'END'), 0)
        
        if atk_opts:
            return [atk_opts[-1]]
        if attach_opts:
            if obs.current and not obs.current.energyAttached:
                return [attach_opts[0]]
        if play_opts:
            return [play_opts[0]]
        return [end_opt]
    min_count = max(sel.minCount, 1)
    return list(range(min(min_count, len(opts))))
