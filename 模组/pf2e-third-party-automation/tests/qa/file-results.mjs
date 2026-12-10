export default async function* fileResults(source) {
  for await (const {type, data} of source) {
    if (type === 'test:summary' && data.file) {
      yield JSON.stringify(data) + '\n';
    }
  }
}
