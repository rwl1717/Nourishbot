import os
import yaml
from crewai import Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from assignments.tools import(
    TitleCaser,
)

# Path to the config directory
CONFIG_DIR = os.path.join(os.path.dirname(__file__), "config")

@CrewBase
class BaseBookBuddyCrew:
    agents_config_path = os.path.join(CONFIG_DIR, "agents.yaml")
    tasks_config_path = os.path.join(CONFIG_DIR, "tasks.yaml")

    def __init__(self, blurb: str):
        self.blurb = blurb

        # Load agents.yaml into self.agents_config
        with open(self.agents_config_path, 'r') as f:
            self.agents_config = yaml.safe_load(f)
        # Load tasks.yaml into self.tasks_config
        with open(self.tasks_config_path, 'r') as f:
            self.tasks_config = yaml.safe_load(f)

    # --------------------
    # Agents
    # --------------------

    @agent
    def genre_detector_agent(self) -> Agent:
        # Create an Agent using self.agents_config["genre_detector_agent"]
        return Agent(
            config=self.agents_config["genre_detector_agent"],
            allow_delegation=False,
            verbose=True
        )

    @agent
    def tagline_writer_agent(self) -> Agent:
        # Create an Agent using self.agents_config["tagline_writer_agent"]
        return Agent(
            config=self.agents_config["tagline_writer_agent"],
            tools=[TitleCaser.enforce],
            allow_delegation=False,
            verbose=True
        )

    # --------------------
    # Tasks
    # --------------------

    @task
    def detect_genre_task(self) -> Task:
        # Create a Task using self.tasks_config["detect_genre_task"]
        task_config = self.tasks_config["detect_genre_task"]

        return Task(
            description=task_config['description'],
            agent=self.genre_detector_agent(),
            expected_output=task_config['expected_output']
        )


    @task
    def write_tagline_task(self) -> Task:
        # Create a Task using self.tasks_config["write_tagline_task"]
        task_config = self.tasks_config["write_tagline_task"]

        return Task(
            description=task_config['description'],
            agent=self.tagline_writer_agent(),
            expected_output=task_config['expected_output']
        )

# --------------------
# Crew Assembly
# --------------------

@CrewBase
class BookBuddyCrew(BaseBookBuddyCrew):
    @crew
    def crew(self) -> Crew:
        # Assemble agents and tasks in sequential order
        tasks = [
            self.detect_genre_task(),
            self.write_tagline_task()
        ]
        agents = [
            self.genre_detector_agent(),
            self.tagline_writer_agent()
        ]
        return Crew(
            agents=agents,
            tasks=tasks,
            process=Process.sequential,
            verbose=False
        )


# --------------------
# Main Execution (tests)
# --------------------

if __name__ == "__main__":
    print("=== BookBuddyCrew Test Run ===")
    blurb = "A brave knight sets out on a quest to save the kingdom from a dragon."

    # Instantiate BookBuddyCrew with the blurb
    crew = BookBuddyCrew(blurb=blurb).crew()

    print("\nRunning crew with sample blurb:")
    print(f"Blurb: {blurb}\n")

    # Run crew.kickoff() with correct input and print results
    crew_output = crew.kickoff(inputs={'blurb': blurb})

    print(f"Raw Output: {crew_output}")
