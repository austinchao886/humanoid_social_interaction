# Collection configs

wave_greet/: greeting-wave raw generation and collection.
beckon/: beckon collection.
multi_skill/: wave_greet-to-beckon transition collection.

Single-skill configs declare skill_id and exact action_name from data/skills.json.
Multi-skill configs declare collection_type: multi_skill and skill_schedule events
with time_s, skill_id and action_name. multi_skill is not an eleventh Skill.

The loader validates the registry mapping and adapts to existing collector intent
fields. Generated/processed metadata retains canonical skill fields. Generation
prompts describe source motion; Action Names are Brain-to-Motion command text.
This does not implement model text conditioning.

Only the two existing skills have collection configs. Other registry entries do
not imply implemented capture backends. Source paths, parameters and output paths
are preserved. Changed config fingerprints cannot resume older collections;
choose a new output version for new collection runs.
