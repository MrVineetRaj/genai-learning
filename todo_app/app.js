const taskInput = document.getElementById('task-input');
const taskList = document.getElementById('task-list');
const themeToggleButton = document.getElementById('theme-toggle');

const storedTheme = localStorage.getItem('theme');
if (storedTheme) {
  document.body.classList.toggle('dark', storedTheme === 'dark');
  themeToggleButton.textContent = storedTheme === 'dark' ? 'Switch to Light Theme' : 'Switch to Dark Theme';
} else {
  document.body.classList.remove('dark');
  themeToggleButton.textContent = 'Switch to Dark Theme';
}

function addTask() {
  const taskText = taskInput.value.trim();
  if (!taskText) return;

  const li = document.createElement('li');
  li.textContent = taskText;

  const deleteButton = document.createElement('button');
  deleteButton.textContent = 'Delete';
  deleteButton.onclick = () => li.remove();

  li.appendChild(deleteButton);
  taskList.appendChild(li);
  taskInput.value = '';
}

themeToggleButton.addEventListener('click', () => {
  const isDark = document.body.classList.toggle('dark');
  localStorage.setItem('theme', isDark ? 'dark' : 'light');
  themeToggleButton.textContent = isDark ? 'Switch to Light Theme' : 'Switch to Dark Theme';
});

document.getElementById('add-task').addEventListener('click', addTask);

taskInput.addEventListener('keypress', (event) => {
  if (event.key === 'Enter') {
    addTask();
  }
});
