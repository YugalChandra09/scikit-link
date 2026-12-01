---
title: Visual identity
description: Use the Atlas latente artwork, color roles, page layouts and components in the scikit-link website, documentation, diagrams and plots.
---

# Visual identity

**Atlas latente uses ink for the tables, eucalyptus for a learned pattern and
coral for the sample being traced.** In the full illustration, a thread follows
one sample through two tables to a contour map.

![Atlas latente, with two tables and a learned neighborhood map.](/brand/atlas-latente.svg)

## Artwork

| Use | Artwork |
| --- | --- |
| README header | [Full illustration](/brand/atlas-latente.svg) on the left and the lowercase [scikit-link wordmark](/brand/scikit-link-wordmark.svg) on the right |
| Website hero, large illustrations | [Full illustration](/brand/atlas-latente.svg) with both tables, the sample trace and the contour map |
| Navigation, favicon, small figures that need a project mark | [Compact mark](/brand/atlas-mark.svg) with two gridded tables behind a eucalyptus contour and a coral sample point |

The editable SVGs live in `docs/content/public/brand/`. Each includes light
and dark colors and has a transparent outer background. Keep the aspect ratio
and leave space around the sheets. Set the project name as **scikit-link** in
lowercase alongside the mark when a text label is needed.

## Color roles

| Role | On light backgrounds | On dark backgrounds | Use |
| --- | --- | --- | --- |
| Ink | Aubergine `#36203D` | Pale lilac `#EAD9EC` | Table structure, axes, labels and the compact mark |
| Paper | White `#FFFFFF` | Graphite `#212127` | Figure canvas and sheet surfaces |
| Learned pattern | Eucalyptus `#35877B` | Mint `#86CBBB` | Fitted curves, neighborhood boundaries and aggregated features |
| Selected sample | Coral `#E8704F` | Light coral `#FF9979` | The observation being followed and its path through a figure |

Web diagrams inherit `--sl-ink`, `--sl-paper`, `--sl-pattern` and
`--sl-sample` from the VitePress theme. `--sl-pattern-soft` mixes eucalyptus
half and half with paper; use it for large filled areas such as bars, and a
10 to 15% tint of eucalyptus for highlighted table cells, so green never
dominates a table. Body copy uses the theme text color.
For links and buttons, use VitePress's brand tokens, which provide stronger
contrast than eucalyptus on white. Keep warnings and errors in their semantic
theme colors.

## Page and figure design

Use a white or graphite canvas. Set page titles in Instrument Serif and body
copy in the VitePress sans serif. Use monospace for column names and values.
The landing page places the full illustration beside the headline. A worked
example uses table headers, aligned values and a caption that explains the
calculation. Use this pattern when a guide introduces a relational operation.
The site bundles Instrument Serif under the [SIL Open Font License](/brand/instrument-serif-license.txt).

Keep all hero text in the ink color. Use scale, spacing and italic type for
emphasis. Reserve eucalyptus and coral for the visual relationships they
describe. Introduce a feature with a worked example, and include a caption
only when it helps readers interpret the data. A gradient on a headline,
a decorative badge or a row of identical benefit cards adds little to a
reader following a sample across tables. Backgrounds stay flat: no glow, no
halos, no gradient or dot-grid backdrops and no drop shadows. Hover states move
a card by a couple of pixels and darken its border, nothing more.

Markdown tables have a rounded frame, small uppercase monospace headers, the
first column in ink and no zebra stripes. A two-column table reads as term and
description, so its first column takes 30% of the width. Example tables with
only a few short values belong in a figure at their natural width, not in a
full-width Markdown table.

These choices draw on [Anthropic’s observations about repeated patterns in generated interfaces](https://claude.com/resources/articles/improving-frontend-design-through-skills)
and [Nielsen Norman Group’s visual hierarchy principles](https://media.nngroup.com/media/articles/attachments/Principles_Visual_Design-A4.pdf).

## Landing page

The landing page (`docs/site/index.md`, styles in `home.css`) reads as one
editorial column of numbered sections. Keep this order when adding content:

1. **Hero.** Lead with the headline in Instrument Serif and set one phrase in
   italics. Follow it with a short example, a filled ink button for the
   documentation, underlined secondary links and a copyable install command.
   The full illustration sits beside the copy.
2. **Numbered sections.** Each starts with a kicker in coral monospace capitals
   (`01 · The idea`), a serif heading and a short paragraph. Sections are
   separated by a hairline rule, not by background bands.
3. **Split sections.** Copy on one side and a figure or tabbed code on the
   other, alternating sides. Figures and code panels get a soft ink shadow so
   they read as objects on the page.
4. **Learn more index.** A list of rows (serif title, gray summary, coral
   arrow) instead of cards. Each row links to an indexable page.
5. **Closing band.** The only filled block on the page: ink background with a
   faint dot grid, paper text, the italic phrase in coral and one call to
   action.

Markdown inside the landing page's HTML (code blocks, `::: code-group`) must be
wrapped in an element with the `vp-doc` class and separated by blank lines, so
VitePress highlights it and adds the copy button. Keep those lines unindented.

## Components

| Component | Where | Use |
| --- | --- | --- |
| `RelationalExample` | Landing page, documentation home | Three small sheets on a flat panel: `customers` and `orders` side by side (PK and FK marks, a dashed 1 → n link), a coral aggregation pill with an arrow, and the `features` sheet framed in eucalyptus. Sheets keep their natural width (about 15rem), so two-column tables never stretch across the page. Use it, or the same pattern, when a guide introduces an aggregation |
| `RuleTree` | Landing page | A fitted relational tree drawn as nodes. Splits have an ink outline, the root has a coral ring, the taken branch is a thick coral curve, and the prediction leaf is filled with a light eucalyptus tint. Other leaves are dashed |
| Step list (`.atlas-steplist`) | Landing page | Three numbered stages joined by a dashed coral line. The last stage, the fitted model, is filled in eucalyptus. Each stage ends with a monospace sample on a eucalyptus rule |
| `BlogIndex` | Blog | One row per post between hairlines: the date in coral monospace capitals on the left, the title in Instrument Serif and the summary in the secondary text color |
| `DocHeader` | Above the H1 of every documentation page | Coral kicker with a short rule (the sidebar group, or `kicker` in the front matter) and, on the right, reading time and last update in monospace |
| `ApproachDiagram` | Concepts | Three plates, one per approach. Each has a small inline SVG in the Atlas latente language (skewed ink sheets, coral thread, eucalyptus for what is learned) over a flat panel. The caption explains what happens to the customer and order rows |
| `LeakageDiagram` | Concepts | Two panels that contrast a leaking and a safe way to compute features. Test rows are coral and dashed; the safe panel has a eucalyptus tint |
| `CompareMatrix` | Comparison | Capability matrix with round marks: a eucalyptus check for yes, a coral half-filled circle for partial and a small gray dot for no, drawn as SVG. The scikit-link column is tinted |
| `RoadmapTimeline` | Roadmap | Vertical dashed line with one card per phase (First release, Next). Phases, not version numbers. The phase in progress has a solid coral dot, without a halo |
| `BenchmarkBoard` | Benchmarks | One card per dataset and task, built from `benchmarks/results/*.json`. Horizontal bars sorted by score: scikit-link in coral, the best other method in eucalyptus, the rest in gray. Reported results carry a `reported` tag. Without results it shows an empty state, never placeholder numbers |
| `ReferenceResults` | Benchmarks | Published RelBench scores, copied from the cited papers, with the best score per row in a light eucalyptus tint. The coral scikit-link column reads the runner's result files and says `pending` without a run. Never type a scikit-link number by hand |
| `LinkGrid` | Documentation home | Navigation cards. Each has a framed pictogram drawn for its destination (`icon`: install, api, contribute, changes, concepts, compare, roadmap, benchmarks, tutorials, recipes, data, pipeline, evaluate, inspect, ecosystem, speed), a coral tag, a serif title, one line of text and a dashed footer with the path and an arrow. Use for navigation, not for lists of benefits |
| `VersionSwitcher` | Navigation bar and mobile menu of every documentation build | A pill-shaped select in monospace listing `X.Y (stable)`, older versions and `dev (unreleased)` |
| `VersionBanner` | Every documentation build | Says when the reader is not on the stable version |

<script setup>
import RuleTree from '../../.vitepress/theme/components/RuleTree.vue'
</script>

<RuleTree />

## Documentation pages

The documentation and the indexable pages of the landing site share
`custom.css`:

- **Lead paragraph.** Answer the page's question in the first one or two
  sentences. Set the answer in bold.
- **Headings.** H1 and H2 in Instrument Serif; H3 in the sans serif, semibold.
  H2 has space above it instead of a top border.
- **Tables.** One rounded frame with a hairline, a quiet header in the soft
  background and no zebra stripes. The first column is the row label.
- **Code.** Rounded blocks with a hairline in both themes. Use `::: code-group`
  for alternatives (two APIs, or code and its output).
- **Notes.** `info`, `tip`, `warning` and `danger` containers have a colored left
  rule on the alternate background: brand for info, eucalyptus for tips and the
  semantic colors for warnings and errors.
- **Glossaries.** Definition lists, with the term in ink and the definition in
  the secondary text color.
- **Page header.** `DocHeader` is added by the theme; set `kicker` in the
  front matter when the sidebar group is not the right label.
- **Lists.** Bullets are small eucalyptus squares; ordered list numbers are
  coral monospace.
- **Quotes.** Block quotes are pull quotes in Instrument Serif with a coral rule.
- **Steps.** Pages that are a sequence (installation) set
  `pageClass: steps-page`: each H2 gets a numbered circle and its content is
  indented under it.
- **Wide pages.** Comparison and benchmark pages set `pageClass: wide-page`
  and `aside: false` to use the full width.
- **Figures.** Place a figure beside the example it explains. Use alt text
  or a caption to identify the key, value or branch the reader should follow.
- **Backdrop.** A faint ink dot grid sits behind the top of each page and fades
  into the paper.
- **Navigation.** The top bar is translucent with a blur, and the active
  sidebar item is marked in coral.

## Plotting examples

- **Prediction for one sample.** Draw the fitted curve in eucalyptus and mark
  the selected prediction with a coral diamond edged in ink. Label the point
  directly so a grayscale printout still identifies it.
- **Neighborhood plot.** Use eucalyptus contours for regions and ink for
  observations. When comparing groups, vary marker shapes or line styles and
  label the groups. Reserve coral for the selected observation.
- **Relational diagram.** Draw source tables and keys in ink. Trace a selected
  sample in coral and outline the resulting features in eucalyptus.

Plotting functions that draw on axes supplied by the user use these colors as
defaults, preserve explicit user styling and leave global plotting settings
alone. Use the light roles for figures exported on paper and the dark roles for
dark canvases. Label keys on relationship diagrams. For a fitted model,
generate the figure from the estimator in the example so the visible split,
counts and prediction agree with the code. The [shop quickstart](../getting-started/quickstart)
shows both kinds of figure.

## Figures of `sklink.plotting`

The displays of `sklink.plotting` apply these roles without a plotting library.
They draw SVG in Python and add a small inline script for interaction, so a
figure loads nothing from the network and stays complete where scripts do not
run, as in an untrusted notebook or a page exported to PDF.

| Figure | Ink | Eucalyptus | Coral |
| --- | --- | --- | --- |
| `SchemaDisplay` | Tables, keys and the entity | Columns and relationships the model reads | Not used |
| `TreeDisplay` | Node cards and questions | Edges, as wide as the samples they carry | Decision path of the selected sample |
| `ExplanationDisplay` | Expressions and thresholds | Side of the threshold the sample takes; for a forest, each expression's share of the decision paths | The sample's value |
| `ImportanceDisplay` | Tables | Columns and the flows between stages | Not used |
| `ForestDisplay` | Test score, median | Out-of-bag score, tree sizes, where trees ask each expression | Not used |
| `SearchDisplay` | The question the node asks, ringed | Scores of the candidates; filled when the aggregate filters its rows | Not used |
| `LeafSupportDisplay` | Outlined bars for the supplied population | Filled bars for the training population | Not used |
| `FeatureCoverageDisplay` | Canonical expression names and row counts | Share of the supplied rows missing each feature | Not used |
| `CutoffSplitDisplay` | Test cutoffs | Training cutoffs | Training cutoffs that see the test period |
| `LiveFit` | The final summary | Trees grown, pace and out-of-bag score | The fit in progress: its count, the tree being grown, the latest point; a failure |

Coral marks what to look at first: the selected sample, a training cutoff that
leaks the future, or, while a model fits, where the fit is now and whether it
failed. The label horizon and gap are drawn in a muted gray, apart from the
class colors.

Class shares use a muted lilac for the first class and eucalyptus for the
second; further classes follow aubergine, ochre, steel blue and gray, and then
the colors repeat. Titles are set in Instrument Serif with a Georgia fallback,
and every label that takes part in the layout is set in monospace, whose width
Python can predict. The theme follows, in order, an explicit `theme` argument,
the theme of the host (JupyterLab, VS Code or a VitePress page with the `dark`
class) and the system color scheme.
