---
id: "{{id}}"
category: "{{category}}"
domain: "{{domain}}"
domain_num: {{domain_num}}
chapter: "{{chapter_link}}"
stage: "{{stage}}"
order: {{order}}
objectives:
{{objective_links}}
difficulty: {{difficulty}}
level: "{{level}}"
type: "{{type}}"
correct: {{correct}}
source: "{{source}}"
status: new
{{rating}}
tags:
{{tags}}
---

# {{title}}

<!-- scenario -->
> [!abstract] Scenario: {{scenario_title}}
> {{scenario_paragraph}}

<!-- /scenario -->
<!-- story -->
> [!quote] {{story_beat}}

<!-- /story -->
### Question
{{stem}}

<!-- options -->
- **{{letter}}.** {{text}}
<!-- /options -->

### Answer
> [!success]- Show the answer
> {{answer}}

##### Explanation
{{explanation}}

### Why not the others
<!-- feedback -->
> [!{{callout_kind}}]- {{callout_label}}
> {{feedback}}

<!-- /feedback -->
<!-- misconceptions_section -->
**Misconceptions behind the wrong answers**
<!-- misconceptions -->
- **{{letter}}**: {{misconception}}{{confused}}
<!-- /misconceptions -->
<!-- /misconceptions_section -->

<!-- playthrough -->
## Play-through
Chapter {{chapter_link}} · stage {{stage}} · objectives {{objectives_inline}}

### Briefing
<!-- briefing -->
- *{{role}}*: {{text}}
<!-- /briefing -->

**Ask:** {{ask}}

<!-- map -->
```mermaid
{{map_mermaid}}
```

<!-- /map -->
<!-- /playthrough -->
<!-- outcomes_section -->
### Strategies
<!-- outcomes -->
> [!{{outcome_kind}}]- {{letter}}. {{label}} ({{impact}})
<!-- steps -->
> ```mermaid
> {{steps_mermaid}}
> ```
>
<!-- /steps -->
> {{outcome_body}}

<!-- /outcomes -->
<!-- /outcomes_section -->
<!-- playthrough -->
### Resolution
**Rule:** {{rule}}

<!-- analogy -->
**Analogy:** {{analogy_payoff}}

<!-- /analogy -->
<!-- requirements -->
- {{requirement}}
<!-- /requirements -->

<!-- resolution -->
```mermaid
{{resolution_mermaid}}
```

<!-- /resolution -->
<!-- /playthrough -->
<!-- story_lines -->
> [!success] Win: {{story_win}}

> [!failure] Fail: {{story_fail}}

<!-- /story_lines -->
##### References
