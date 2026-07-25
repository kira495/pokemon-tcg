# Reading the meta from replays

> Extracted from `jetthuang__reading-the-meta-from-replays.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Reading the meta from replays

Ladder score jumps around a lot day to day, so instead of trusting the number I
started dumping the public replay JSONs into tables and just looking at what's
actually being played. This notebook is that, cleaned up a bit.

It only touches the public replay files and the card list. No engine, no models,
nothing fancy — decklists and outcomes are already sitting in the JSON, you just
have to pull them out.

Sections: config, card names, load, tag archetypes, then three views — share,
game length, and the attacks each deck leans on.

<!-- notebook cell 2 -->

## Config

Point `REPLAY_GLOB` at a daily episodes dataset. Keep `MAX_FILES` small the first time, it's slow.

<!-- notebook cell 4 -->

## Card names

Just so the tables read as names instead of numbers. If the CSV isn't mounted it falls back to `#id` and everything still runs.

<!-- notebook cell 6 -->

## Load

The thing that took me a while: both players' full 60-card decks show up as the
first long `action` in the opening steps, and the winner is just the sign of the
`rewards`. Once you know that the rest is bookkeeping.

<!-- notebook cell 8 -->

## Tagging decks

I'm just matching against a handful of signature card ids per archetype and
taking the best overlap. It's crude and I haven't filled in every deck — feel
free to add your own buckets, the ids are all visible in the replays. Anything
unmatched falls into Other.

<!-- notebook cell 10 -->

## What's being played

Share across the sample. The Other slice is mostly the decks I didn't tag yet, so take it with a grain of salt.

<!-- notebook cell 12 -->

## Game length

This one's actually useful — you can see the control decks drag games out while the aggro ones end fast.

<!-- notebook cell 14 -->

## Which attacks they use

Counting the attack ids each archetype actually picks. Gives you a rough idea of what each deck is trying to do.

<!-- notebook cell 16 -->

## Notes

The share chart drifts if you re-run it on a different day's dataset, so I keep a
rolling one. Game length is the chart I look at most — it sorts the field into
fast and slow better than anything else here.

Left it at the description stage on purpose. What you do with the map after that
is the actual work. Fork it and fill in the archetypes I skipped if it's handy.
