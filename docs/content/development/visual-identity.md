---
title: Visual identity
description: Use the Atlas latente artwork and color roles in scikit-link documentation, diagrams and plots.
---

# Visual identity

In **Atlas latente**, a coral thread follows one sample across two relational
tables. It ends on a map where neighboring observations share a contour.
The map illustrates the idea of learning from related tables. Individual
estimators can use different representations.

![Atlas latente, with two tables and a learned neighborhood map.](/brand/atlas-latente.svg)

## Artwork

| Use | Artwork |
| --- | --- |
| README, website hero, large illustrations | [Full illustration](/brand/atlas-latente.svg) with both tables, the sample trace and the contour map |
| Navigation, favicon, small figures that need a project mark | [Compact mark](/brand/atlas-mark.svg) with three stepped sheets, one contour and one point |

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
`--sl-sample` from the VitePress theme. Body copy uses the theme text color.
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
reader following a sample across tables.

These choices draw on [Anthropic’s observations about repeated patterns in generated interfaces](https://claude.com/resources/articles/improving-frontend-design-through-skills)
and [Nielsen Norman Group’s visual hierarchy principles](https://media.nngroup.com/media/articles/attachments/Principles_Visual_Design-A4.pdf).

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
dark canvases. Include units, legends or direct labels as appropriate to the data.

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

Class shares use a muted lilac for the first class and eucalyptus for the
second; further classes follow aubergine, ochre, steel blue and gray, and then
the colors repeat. Titles are set in Instrument Serif with a Georgia fallback,
and every label that takes part in the layout is set in monospace, whose width
Python can predict. The theme follows, in order, an explicit `theme` argument,
the theme of the host (JupyterLab, VS Code or a VitePress page with the `dark`
class) and the system color scheme.
