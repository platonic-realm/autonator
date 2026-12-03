# Feedback standard

Reviewers look at a release's preview (or anything else) and leave feedback in free form:

```
feedback/<date>_<dataset name>_v<N>/      one round, naming the release reviewed
  <item id>/                              exactly the item's id as in the preview and manifest.json
    anything: notes (.txt, .md), marked-up images, ...
  response.md                             written by the annotating agent
```

No fields are required: a few words ("pretty good", "too large, could be more refined") are enough. What
matters is the folder name, so each note points at exactly one item.

The annotating agent reads every note and image of a round, then:
1. writes `response.md`: per item, what it understood, what it will change and how (a rule in its notes, a
   tool, or only that item), and where the reviewer can see the result;
2. generalises notes into rules for the whole dataset (e.g. "outline the nucleus, not the cell") rather than
   patching the single item, and records the rules in the next release's `report.md`;
3. names the round in the next release's `version.json` (`feedback`).

Feedback contains no ground truth, so it may be used freely; the report says which items were reviewed, because
those items are no longer an unseen test set.
