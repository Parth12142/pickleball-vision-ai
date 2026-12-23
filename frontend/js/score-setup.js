// Shared by Clip Lab and the court calibration workbench.
export function bindScoreSetup(panel, buttons) {
  const field = name => panel.querySelector(`[id$="-${name}"]`);
  const near = field('score-near');
  const far = field('score-far');
  const team = field('serving-team');
  const number = field('server-number');
  const format = field('score-format');
  const preview = field('opening-preview');
  const hint = field('opening-hint');
  let busy = false;

  function read() {
    const scores = [near, far].map(input => input.valueAsNumber);
    if (!scores.every(score => Number.isSafeInteger(score) && score >= 0)) {
      throw new Error('Enter a whole number of zero or more for each team.');
    }
    if (!['near', 'far'].includes(team.value)) throw new Error('Choose the serving team.');
    const doubles = format.value === 'doubles';
    if (doubles && !['1', '2'].includes(number.value)) {
      throw new Error('Choose server #1 or #2 for doubles.');
    }
    return {
      rally_score: scores,
      serving_team: team.value,
      server_number: doubles ? Number(number.value) : null,
      score_format: format.value,
    };
  }

  function sync() {
    const doubles = format.value === 'doubles';
    number.disabled = !doubles;
    number.required = doubles;
    number.closest('label').hidden = !doubles;
    if (!doubles) number.value = '';
    let ready = false;
    try {
      const {rally_score: [a, b], server_number: server} = read();
      const call = team.value === 'near' ? [a, b] : [b, a];
      if (doubles) call.push(server);
      preview.textContent = call.join('-');
      hint.textContent = `Team ${team.value === 'near' ? 'A' : 'B'} serves first. The serving team’s score is shown first.`;
      ready = true;
    } catch (error) {
      preview.textContent = 'Required';
      hint.textContent = !near.value && !far.value
        ? 'Team A is closest to the camera. Team B is on the far side.'
        : error.message;
    }
    for (const button of buttons) button.disabled = busy || !ready;
  }

  function reset() {
    for (const input of [near, far, team, number]) input.value = '';
    format.value = 'doubles';
    sync();
  }

  panel.addEventListener('input', sync);
  panel.addEventListener('change', sync);
  reset();
  return {read, reset, setBusy(value) { busy = value; sync(); }};
}
