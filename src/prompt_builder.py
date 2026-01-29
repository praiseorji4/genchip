"""
GenCHiP Prompt Builder
Constructs prompts following the exact structure from the paper.
"""
from typing import Dict, List, Optional


class GenCHiPPromptBuilder:
    """
    Builds prompts for GenCHiP code generation.
    
    Structure (from GenCHiP paper):
    1. System/Developer prompt (static)
    2. Task description (dynamic)
    3. Robot control API docstring (static)
    4. Hard rules (static)
    5. Strategy hints (static)
    6. Few-shot examples (static per environment)
    """
    
    def __init__(self):
        """Initialize prompt builder with static components."""
        
        # System prompt (enforces code-only output)
        self.system_prompt = """You are generating robot policy code for a real MuJoCo simulation.

You MUST obey all rules below.

You are NOT allowed to explain, comment, or describe anything.
You must output ONLY valid Python code.

You do NOT have access to loops, conditionals, or function definitions.
You may ONLY call the provided API functions exactly as documented.

Any violation will cause immediate failure.

Use small force thresholds for contact detection.
Use larger thresholds for alignment confirmation.

"""
        
        # API docstring
        self.api_docstring = """AVAILABLE API:

move(
    translation: [dx, dy, dz],
    constraint: str,
    stiffness: float
)

DESCRIPTION:
- Executes a compliant Cartesian motion.
- Motion proceeds incrementally.
- Motion TERMINATES automatically when the constraint becomes true.

ARGUMENTS:
- translation: relative movement in meters.
- constraint: a force or torque condition.
- stiffness: 0.0 (very soft) to 1.0 (very stiff).

CONSTRAINT SYNTAX:
- force.x, force.y, force.z
- torque.x, torque.y, torque.z
- Operators: > < >= <=
- Example: "force.z > 2.0"

IMPORTANT:
- The function blocks until the constraint is met or motion ends."""
        
        # Hard rules
        self.hard_rules = """RULES (NON-NEGOTIABLE):

1. Output ONLY Python code.
2. NO comments.
3. NO markdown.
4. NO explanations.
5. NO new functions.
6. NO loops.
7. NO conditionals.
8. Do NOT import anything.
9. Do NOT call undefined functions.
10. ONLY call move()."""
        
        # Strategy hints
        self.strategy_hints = """HINTS:

- Use low stiffness to allow contact.
- Use force.z to detect surface contact.
- Use lateral force changes to detect hole edges.
- Use small translations.
- Sequence multiple move() calls."""
        
        # Few-shot examples (from GenCHiP paper)
        self.examples = {
            "circular": [
                ("Simple downward insertion", 
                 'move([0.0, 0.0, -0.01], "force.z > 2.0", 0.3)'),
                
                ("Insertion with deeper target",
                 'move([0.0, 0.0, -0.01], "force.z > 2.0", 0.3)\nmove([0.0, 0.0, -0.015], "force.z > 5.0", 0.2)'),
            ],
            
            "star": [
                ("Lateral search pattern",
                 'move([0.005, 0.0, 0.0], "force.x > 3.0", 0.2)\nmove([-0.005, 0.0, 0.0], "force.x < -3.0", 0.2)\nmove([0.0, 0.0, -0.01], "force.z > 2.0", 0.3)'),
                
                ("Cross-pattern alignment",
                 'move([0.002, 0.002, 0.0], "force.x > 3.0", 0.2)\nmove([-0.002, -0.002, 0.0], "force.y > 3.0", 0.2)\nmove([0.0, 0.0, -0.01], "force.z > 2.0", 0.25)'),
            ],
            
            "halfpipe": [
                ("Sweep search for asymmetric opening",
                 'move([0.005, 0.0, 0.0], "force.x > 4.0", 0.2)\nmove([-0.010, 0.0, 0.0], "force.x < -4.0", 0.2)\nmove([0.005, 0.0, 0.0], "force.x > 2.0", 0.25)'),
                
                ("Biaxial alignment search",
                 'move([0.005, 0.0, 0.0], "force.x > 3.0", 0.2)\nmove([0.0, 0.005, 0.0], "force.y > 3.0", 0.2)\nmove([0.0, 0.0, -0.010], "force.z > 2.5", 0.25)'),
            ]
        }
    
    def build_task_description(self, peg_type: str, additional_context: str = "") -> str:
        """
        Build task description.
        
        Args:
            peg_type: One of ['circular', 'star', 'halfpipe']
            additional_context: Optional extra context
        
        Returns:
            Task description string
        """
        base_description = f"""TASK:
Insert the {peg_type} peg into its matching hole.

The peg starts slightly misaligned.
The robot must rely on force feedback, not precise geometry."""
        
        if additional_context:
            base_description += f"\n\n{additional_context}"
        
        return base_description
    
    def format_examples(self, peg_type: str, num_examples: int = 2) -> str:
        """
        Format few-shot examples for given peg type.
        
        Args:
            peg_type: One of ['circular', 'star', 'halfpipe']
            num_examples: Number of examples to include
        
        Returns:
            Formatted examples string
        """
        if peg_type not in self.examples:
            return ""
        
        examples_list = self.examples[peg_type][:num_examples]
        
        formatted = []
        for desc, code in examples_list:
            formatted.append(f"EXAMPLE ({desc}):\n\n{code}\n")
        
        return "\n".join(formatted)
    
    def build_prompt(
        self,
        peg_type: str,
        num_examples: int = 2,
        additional_context: str = "",
        mode: str = "few-shot"
    ) -> str:
        """
        Build complete GenCHiP prompt.
        
        Args:
            peg_type: One of ['circular', 'star', 'halfpipe']
            num_examples: Number of few-shot examples (0 for zero-shot)
            additional_context: Optional task-specific context
            mode: 'few-shot' or 'zero-shot'
        
        Returns:
            Complete prompt string
        """
        sections = []
        
        # System prompt
        sections.append("# SYSTEM / DEVELOPER PROMPT\n\n" + self.system_prompt)
        
        # Task description
        task_desc = self.build_task_description(peg_type, additional_context)
        sections.append("# TASK DESCRIPTION\n\n" + task_desc)
        
        # API docstring
        sections.append("# ROBOT CONTROL API\n\n" + self.api_docstring)
        
        # Hard rules
        sections.append("# HARD RULES\n\n" + self.hard_rules)
        
        # Strategy hints
        sections.append("# STRATEGY HINTS\n\n" + self.strategy_hints)
        
        # Few-shot examples (if mode is few-shot and num_examples > 0)
        if mode == "few-shot" and num_examples > 0:
            examples_str = self.format_examples(peg_type, num_examples)
            if examples_str:
                sections.append("# FEW-SHOT EXAMPLES\n\n" + examples_str)
        
        # Final instruction
        sections.append("# OUTPUT\n\nGenerate the Python code now:")
        
        return "\n\n" + "="*70 + "\n\n".join(sections) + "\n\n" + "="*70 + "\n"
    
    def build_zero_shot_prompt(self, peg_type: str, additional_context: str = "") -> str:
        """Build zero-shot prompt (no examples)."""
        return self.build_prompt(
            peg_type=peg_type,
            num_examples=0,
            additional_context=additional_context,
            mode="zero-shot"
        )
    
    def build_few_shot_prompt(
        self,
        peg_type: str,
        num_examples: int = 2,
        additional_context: str = ""
    ) -> str:
        """Build few-shot prompt (with examples)."""
        return self.build_prompt(
            peg_type=peg_type,
            num_examples=num_examples,
            additional_context=additional_context,
            mode="few-shot"
        )


print("✓ GenCHiP Prompt Builder loaded")
